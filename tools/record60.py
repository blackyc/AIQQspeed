"""60fps 按键录制 + 20Hz 画面/速度录制（同一台车的干净基线）。

问题：早先 record_demo 在同一个循环里抓帧+写盘，实际只有 15.87Hz，
起步那种 30~50ms 的操作会被抹平。

这里拆成两路：
  按键线程：100Hz 轮询 GetAsyncKeyState，只记录「变化时刻」（事件式，体积极小）
  主线程：20Hz 存帧 + 读 HUD 速度（给训练/分析用）

用法：
    python -m tools.record60 --secs 45 --tag my_best
    # 按 Ctrl+C 或到时自动结束；结束后会打印按键统计
输出：
    data/demos/kb60_<tag>_<hhmmss>/
        keys_events.jsonl   {t, keys:[...]}      （只在变化时写）
        frames/000123_002.45.jpg
        frames.jsonl        {t, f, spd}
        meta.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import threading
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
user32 = ctypes.WinDLL("user32", use_last_error=True)

# 键名 -> VK。用 Q/E 作为漂移/道具（人类习惯，且不与 W/方向键冲突）
KEYS = {
    "UP": (0x26,),
    "DOWN": (0x28,),
    "LEFT": (0x25,),
    "RIGHT": (0x27,),
    "ACCEL_W": (0x57,),
    "DRIFT_Q": (0x51,),
    "NITRO_E": (0x45,),
    "DRIFT_SHIFT": (0x10,),
    "ITEM_CTRL": (0x11,),
}


def pressed(vks) -> bool:
    return any(user32.GetAsyncKeyState(vk) & 0x8000 for vk in vks)


class KeyThread(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.stop_flag = False
        self.events: list[tuple[float, tuple[str, ...]]] = []
        self.n = 0
        self.t0 = time.monotonic()

    def run(self) -> None:
        last: tuple[str, ...] | None = None
        while not self.stop_flag:
            now = time.monotonic()
            cur = tuple(sorted(k for k, vks in KEYS.items() if pressed(vks)))
            if cur != last:
                self.events.append((round(now - self.t0, 4), cur))
                last = cur
            self.n += 1
            time.sleep(0.004)  # ~150-200Hz，足够覆盖 16ms 级操作

    def stop(self) -> None:
        self.stop_flag = True
        self.join(timeout=1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=45.0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--hz", type=float, default=20.0, help="画面落盘频率")
    ap.add_argument("--video", action="store_true", help="同时存 60fps 原始帧到内存不可行，默认只存 20Hz")
    a = ap.parse_args()

    from qqracing.vision.speed_ocr import load_templates, read_speed

    try:
        tpl = load_templates()
    except FileNotFoundError:
        tpl = None

    out = ROOT / "data" / "demos" / f"kb60_{a.tag}_{time.strftime('%H%M%S')}"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    print(f"录制到 {out}\n{a.secs:.0f}s，现在开始开车（Ctrl+C 提前结束）")

    kt = KeyThread()
    kt.start()
    rows = []
    n = 0
    t0 = time.monotonic()
    nxt = 0.0
    try:
        while time.monotonic() - t0 < a.secs:
            el = time.monotonic() - t0
            if el < nxt:
                time.sleep(0.002)
                continue
            img, _ = grab()
            if img is None:
                time.sleep(0.01)
                continue
            name = f"{n:06d}_{el:07.3f}.jpg"
            cv2.imwrite(str(out / "frames" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            spd = read_speed(img, tpl).value if tpl else None
            rows.append({"t": round(el, 4), "f": name, "spd": spd})
            n += 1
            nxt = el + 1.0 / a.hz
    except KeyboardInterrupt:
        print("\n[中断]")
    finally:
        kt.stop()

    (out / "keys_events.jsonl").write_text(
        "\n".join(json.dumps({"t": t, "keys": list(k)}) for t, k in kt.events) + "\n", encoding="utf-8")
    (out / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(
        {"tag": a.tag, "frame_hz": a.hz, "frames": len(rows), "key_polls": kt.n,
         "key_events": len(kt.events), "keys": list(KEYS)}, ensure_ascii=False, indent=2), encoding="utf-8")

    dur = max(1e-6, rows[-1]["t"] if rows else a.secs)
    print(f"\n帧 {len(rows)} | 实际帧率 {len(rows)/dur:.1f}Hz | 按键轮询 {kt.n} 次 ({kt.n/dur:.0f}Hz) "
          f"| 事件 {len(kt.events)}")
    duty: dict[str, int] = {}
    prev_t = 0.0
    prev_keys: tuple[str, ...] = ()
    for t, keys in kt.events + [(dur, ())]:
        for k in prev_keys:
            duty[k] = duty.get(k, 0) + 1
        prev_t, prev_keys = t, keys
    print("出现过的按键:", sorted({k for _, ks in kt.events for k in ks}))
    print(f"输出 {out}")


def grab():
    """优先用提权桥抓帧（不需要 OBS）。"""
    global _bridge
    if "_bridge" not in globals() or _bridge is None:
        from qqracing.bridge.client import Bridge

        _bridge = Bridge()
        _bridge.connect()
    return _bridge.grab(scale=1.0)


_bridge = None


if __name__ == "__main__":
    main()
