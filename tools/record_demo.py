"""人工演示录制：只采集画面 + 轮询你的真实按键，不注入任何输入。

用途：行为克隆（BC）的训练数据。你手动跑圈，它记录 (帧, 按键) 对。

    python -m tools.record_demo --secs 180 --hz 20
    python -m tools.record_demo --secs 60 --hz 20 --size 640x360

产出 data/demos/<ts>/
    frames/000123_12.34.jpg     (时间戳命名，便于对齐)
    demo.jsonl                  {t, frame, accel, brake, left, right, drift, item}
    meta.json

按键用 GetAsyncKeyState 全局轮询（不挂钩子、不注入、ACE 不感知），
WASD 与方向键都映射到同一组动作，漂移 SHIFT/Q、道具 CTRL/E。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import cv2

from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.obs import ObsGrabber
from qqracing.vision.ui import race_score

DATA = Path(__file__).resolve().parent.parent / "data"
user32 = ctypes.WinDLL("user32", use_last_error=True)

# 动作 -> 物理键 VK 列表
ACTIONS = {
    "accel": (0x57, 0x26),        # W / UP
    "brake": (0x53, 0x28),        # S / DOWN
    "left": (0x41, 0x25),         # A / LEFT
    "right": (0x44, 0x27),        # D / RIGHT
    "drift": (0x10, 0x51),        # SHIFT / Q
    "item": (0x11, 0x45),         # CTRL / E
}


def pressed(vks: tuple[int, ...]) -> bool:
    return any(user32.GetAsyncKeyState(vk) & 0x8000 for vk in vks)


def snapshot() -> dict[str, int]:
    d = {name: int(pressed(vks)) for name, vks in ACTIONS.items()}
    d.setdefault("nitro", int(pressed((0x57,))))
    return d


class KeySource:
    """优先用提权桥读按键（UIPI 会屏蔽中等完整性进程的 GetAsyncKeyState）。"""

    def __init__(self, use_bridge: bool = True) -> None:
        self.bridge = None
        self.mode = "local"
        if use_bridge:
            try:
                from qqracing.bridge.client import Bridge

                self.bridge = Bridge()
                self.bridge.connect()
                st = self.bridge.key_states()
                self.mode = "bridge"
                print(f"按键源: 提权桥（sample={st}）")
            except Exception as e:  # noqa: BLE001
                print(f"[警告] 连不上提权桥（{type(e).__name__}），改用本地轮询。")
                print("       游戏是管理员进程时，本地轮询读到全 0 —— 演示数据就废了。")
                print("       请以管理员运行 start_bridge_admin.bat 后重试。")
        else:
            print("按键源: 本地轮询")

    def read(self) -> dict[str, int]:
        if self.bridge is not None:
            try:
                return self.bridge.key_states()
            except Exception:  # noqa: BLE001
                self.bridge = None
                print("[警告] 桥断开，降级为本地轮询")
        return snapshot()

    def close(self) -> None:
        if self.bridge is not None:
            try:
                self.bridge.close()
            except Exception:  # noqa: BLE001
                pass


class KeyPoller:
    """独立线程高频轮询真实按键，产出「事件流」，不受存图帧率限制。

    为什么必须单独开线程：
      - 存图受 OBS vcam（16.7ms/帧）和 JPEG 编码限制，实测最高 21Hz；
      - 但动作真值（尤其 <100ms 的短按、漂移起止）要求 ≥120Hz 才能分辨。
    事件流与帧各自带时间戳，离线按时间对齐即可 —— 这样"标签"不再依赖任何屏幕 OCR。
    """

    def __init__(self, src, hz: float = 120.0) -> None:
        import threading

        self.src = src
        self.dt = 1.0 / max(20.0, hz)
        self.events: list[tuple[float, str, int]] = []
        self._state: dict[str, int] = {}
        self._last_t = 0.0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, name="keypoller", daemon=True)
        self.samples = 0
        self.max_age = 0.0
        self._t0 = None

    def start(self, t0: float) -> None:
        self._t0 = t0
        self._th.start()

    def stop(self) -> None:
        self._stop.set()
        self._th.join(timeout=1.0)

    def _loop(self) -> None:
        import time as _t

        prev: dict[str, int] = {}
        while not self._stop.is_set():
            now = _t.monotonic() - self._t0
            try:
                st = self.src.read()
            except Exception:  # noqa: BLE001
                st = prev
            self.samples += 1
            for k, v in st.items():
                if v != prev.get(k, 0):
                    self.events.append((round(now, 4), k, int(v)))
            prev = st
            self._state = st
            self._last_t = now
            # 挤掉落后的采样时间，保持恒定频率
            sleep = self.dt - (_t.monotonic() - self._t0 - now)
            if sleep > 0:
                _t.sleep(sleep)

    def state(self) -> tuple[dict[str, int], float]:
        """返回（最近一次按键状态, 状态距现在多少 ms）。"""
        import time as _t

        age = 0.0 if self._t0 is None else (_t.monotonic() - self._t0 - self._last_t) * 1000.0
        age = max(0.0, age)
        self.max_age = max(self.max_age, age)
        return dict(self._state), round(age, 1)

    def rates(self) -> dict[str, float]:
        n = max(1, self.samples)
        return {k: round(sum(1 for _, kk, v in self.events if kk == k and v) / n, 3)
                for k in {k for _, k, _ in self.events}}


def wait_obs(timeout: float = 90.0):
    """等 OBS WebSocket 就绪（刚启动时会返回 207）。"""
    from qqracing.vision.obs import ObsLink

    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            link = ObsLink()
            link.current_scene()
            return link
        except Exception as e:  # noqa: BLE001
            print(f"  等待 OBS ... {type(e).__name__}: {str(e)[:60]}")
            time.sleep(3)
    raise SystemExit("OBS 未就绪：确认 OBS 已启动且 WebSocket 已启用")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=120)
    ap.add_argument("--hz", type=float, default=60.0, help="落盘帧率（IL 训练用 60）")
    ap.add_argument("--key-hz", type=float, default=120.0, help="按键轮询频率（事件流，独立于帧率）")
    ap.add_argument("--size", default="1280x800", help="落盘尺寸 WxH（默认原生分辨率）")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--preview", action="store_true", help="显示实时窗口(会抢焦点，勿用)")
    ap.add_argument("--no-bridge", action="store_true", help="不用提权桥，本地轮询按键")
    a = ap.parse_args()

    w, h = (int(x) for x in a.size.lower().split("x"))
    run_id = a.run_id or time.strftime("%Y%m%d_%H%M%S")
    out = DATA / "demos" / run_id
    (out / "frames").mkdir(parents=True, exist_ok=True)

    enable_dpi_awareness()
    log = (out / "demo.jsonl").open("w", encoding="utf-8")
    meta = {"run_id": run_id, "hz": a.hz, "size": [w, h], "actions": list(ACTIONS)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    keysrc = KeySource(use_bridge=not a.no_bridge)
    print(f"录制到 {out}")
    print(f"{a.secs:.0f}s @ {a.hz:.0f}Hz, {w}x{h} —— 现在去开车，Ctrl+C 提前结束\n")

    n = 0
    t0 = time.monotonic()
    nxt = 0.0
    from collections import defaultdict
    counts = defaultdict(int)
    link = wait_obs()
    poller = KeyPoller(keysrc, hz=a.key_hz)
    poller.start(t0)
    print(f"按键轮询 {a.key_hz:.0f}Hz（独立线程）｜存帧 {a.hz:.0f}Hz")
    with ObsGrabber(backend="vcam", size=(1280, 800), link=link) as g:
        try:
            while time.monotonic() - t0 < a.secs:
                el = time.monotonic() - t0
                keys, age_ms = poller.state()
                img = g.grab().image
                if el >= nxt:
                    small = img if (w, h) == (img.shape[1], img.shape[0]) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                    name = f"{n:06d}_{el:07.2f}.jpg"
                    cv2.imwrite(str(out / "frames" / name), small, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    log.write(json.dumps({"t": round(el, 3), "f": name,
                                          "rs": round(float(race_score(img)), 3),
                                          "key_age_ms": age_ms, **keys}) + "\n")
                    for k, v in keys.items():
                        counts[k] += v
                    n += 1
                    nxt += 1.0 / a.hz
                    if nxt < el:  # 落后太多就不追，避免连拍
                        nxt = el + 1.0 / a.hz
                if a.preview:
                    cv2.imshow("rec", img)
                    if cv2.waitKey(1) == 27:
                        break
        except KeyboardInterrupt:
            print("\n[中断]")
        finally:
            log.close()
            if a.preview:
                cv2.destroyAllWindows()

    keysrc.close()
    dur = time.monotonic() - t0
    # 事件流落盘：高频（默认 120Hz）的按键按下/抬起时刻，独立于帧率
    try:
        poller.stop()
        with (out / "keys_events.jsonl").open("w", encoding="utf-8") as fe:
            for t_ev, k, v in poller.events:
                fe.write(json.dumps({"t": t_ev, "key": k, "down": v}) + "\n")
        print(f"按键事件 {len(poller.events)} 条，轮询 {poller.samples} 次，"
              f"状态最大滞后 {poller.max_age:.0f}ms -> keys_events.jsonl")
    except Exception as e:  # noqa: BLE001
        print(f"[警告] 事件流落盘失败：{e}")
    # 用落盘记录的真实时间戳算实测采样率，回写 meta（历史数据：声明 20Hz，实测 15.87Hz）
    try:
        ts = []
        with (out / "demo.jsonl").open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if line:
                    ts.append(json.loads(line)["t"])
        dts = sorted(round((b - a) * 1000, 1) for a, b in zip(ts, ts[1:]))
        med = dts[len(dts) // 2] if dts else 0.0
        measured = round(1000.0 / med, 2) if med else 0.0
        meta.update({"hz": a.hz, "hz_declared": a.hz, "hz_measured": measured,
                     "frames": len(ts), "duration_s": round(dur, 2)})
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if measured and abs(measured - a.hz) / a.hz > 0.10:
            print(f"!! 实测 {measured}Hz 与目标 {a.hz}Hz 偏差 >10%："
                  f"按帧序号定义的时序偏移会失真，重训前先看 docs/demo_timing_analysis.md")
    except Exception as e:
        print(f"[warn] 回写实测帧率失败: {e}")
    ratio = {k: round(v / max(n, 1), 2) for k, v in counts.items()}
    print(f"\n录制 {dur:.1f}s，{n} 帧 -> {out}")
    print(f"按键占空比: {ratio}")
    if sum(counts.values()) == 0:
        print("!! 全程没检测到任何按键：检查窗口是否前台 / 是否用 WASD 或方向键")


if __name__ == "__main__":
    main()
