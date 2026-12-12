"""闭环驾驶：OBS 采集线程 + BC 模型推理 + 提权桥注入。

架构（解决单线程只有 43fps 的问题）：
    采集线程 60fps 不断读 vcam -> 最新 3 帧放进环形缓冲
    主线程按自己节奏取「最新」3 帧推理 -> 直接注入，不等待采集

    python -m tools.drive_bc --model data/models/bc_xxx.pt --secs 60
    python -m tools.drive_bc --dry            # 只推理不注入
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from qqracing.bc.data import ACTION_KEYS, ACTIONS
from qqracing.bridge.client import Bridge
from qqracing.game import window
from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.obs import ObsGrabber
from tools.train_bc import BCNet

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


class Capture:
    """采集线程：**在同一个线程内打开并读取** vcam。

    DirectShow 设备是线程亲和的：在一个线程 open、另一个线程 read 会直接阻塞。
    所以在 _loop 内部创建 ObsGrabber，避免跨线程句柄。
    """

    def __init__(self, size=(1280, 800)) -> None:
        self.size = size
        self.buf: deque[np.ndarray] = deque(maxlen=8)
        self.stop_flag = False
        self.n = 0
        self.errs = 0
        self.last_err = ""
        self.ready = threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        g = None
        try:
            g = ObsGrabber(backend="vcam", size=self.size)
            self.ready.set()
            while not self.stop_flag:
                try:
                    self.buf.append(g.grab().image)
                    self.n += 1
                except Exception as e:  # noqa: BLE001
                    self.errs += 1
                    self.last_err = f"{type(e).__name__}: {e}"
                    time.sleep(0.05)
        except Exception as e:  # noqa: BLE001
            self.last_err = f"open fail: {type(e).__name__}: {e}"
            self.ready.set()
        finally:
            if g is not None:
                try:
                    g.close()
                except Exception:  # noqa: BLE001
                    pass

    def start(self) -> None:
        self.th.start()

    def latest(self) -> list[np.ndarray]:
        return list(self.buf)

    def close(self) -> None:
        self.stop_flag = True
        self.th.join(timeout=2.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--secs", type=float, default=60)
    ap.add_argument("--size", default=None, help="默认取模型里的 size")
    ap.add_argument("--thr", type=float, default=0.5, help="动作阈值")
    ap.add_argument("--hz", type=float, default=60)
    ap.add_argument("--dry", action="store_true", help="只推理不注入")
    ap.add_argument("--log", default=None)
    ap.add_argument("--wait-only", action="store_true",
                    help="不点开始，只等比赛画面出现后接管（开局由人点）")
    ap.add_argument("--auto-start", action="store_true",
                    help="先在房间点开始游戏，等画面进入比赛后再接管")
    ap.add_argument("--wait-race", type=float, default=40.0, help="等待进入比赛的秒数上限")
    a = ap.parse_args()
    w, h = 0, 0
    if a.size:
        w, h = (int(x) for x in a.size.lower().split("x"))


    enable_dpi_awareness()
    ck = torch.load(a.model, map_location="cuda" if torch.cuda.is_available() else "cpu")
    if not a.size:
        a.size = "x".join(str(v) for v in ck["args"].get("size", [160, 90]))
        w, h = (int(x) for x in a.size.split("x"))
    window_n = ck["args"]["window"]
    offsets = ck["args"].get("offsets")
    need = window_n if not offsets else max(abs(o) for o in offsets) + 1
    net = BCNet(in_ch=ck["args"].get("in_ch", 3 * window_n), n_out=len(ACTIONS),
                width=ck["args"]["width"])
    net.load_state_dict(ck["model"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(dev).eval()
    print(f"模型 {a.model} | window {window_n} | 输入 {w}x{h} | device {dev}")

    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("游戏未运行")
    window.focus(hwnd)
    time.sleep(0.5)

    if a.auto_start and not a.wait_only:
        from qqracing.race import BTN_START

        tb = Bridge()
        tb.connect()
        tb.click(*BTN_START)
        tb.close()
        print("已点开始游戏，等待进入比赛 ...")

    logf = open(a.log, "w", encoding="utf-8") if a.log else None
    cap = Capture()
    cap.start()
    time.sleep(1.0)

    b = Bridge()
    b.connect()
    b.clear_stop()      # 上一次 abort 会把停止标志留在桥里，不清就永远注入不了
    b.release()
    print(f"桥 admin={b.info().get('is_admin')} | dry={a.dry} | stop_flag 已清除")

    if a.auto_start or a.wait_only:
        from qqracing.vision.ui import detect

        t_end = time.monotonic() + a.wait_race
        while time.monotonic() < t_end:
            fr = cap.latest()
            if len(fr) >= 2 and detect(fr[-1], fr[-2]).name == "race":
                print(f"进入比赛，接管（等待 {a.wait_race - (t_end - time.monotonic()):.1f}s）")
                break
            time.sleep(0.2)
        else:
            print("[警告] 超时未见比赛画面，仍按当前帧开始推理")
    print(f"跑 {a.secs:.0f}s @ {a.hz:.0f}Hz，前台={window.is_foreground(hwnd)}，Ctrl+C 停止\n")

    t_wait = time.monotonic()
    while len(cap.latest()) < 1 and time.monotonic() - t_wait < 6:
        time.sleep(0.2)
    if len(cap.latest()) < 1:
        print(f"[致命] 采集线程没拿到帧：errs={cap.errs} last={cap.last_err}")
        print("       多半是另一个进程占着虚拟摄像头（残留 python），先关掉它再跑")
        cap.close()
        b.close()
        return

    n_sent = 0
    t0 = time.monotonic()
    nxt = t0
    hold: list[str] = []
    last_send = 0.0
    win_buf: list = []
    last_push = 0.0
    send_fail = 0
    duty = {k: 0 for k in ACTIONS}
    try:
        iters = skips = 0
        while time.monotonic() - t0 < a.secs:
            iters += 1
            if not window.is_foreground(hwnd):
                window.focus(hwnd)
            frames = cap.latest()
            if len(frames) < window_n:
                skips += 1
                time.sleep(0.01)
                continue
            now_m = time.monotonic()
            if now_m - last_push >= 1.0 / 20.0:
                win_buf.append(frames[-1])
                win_buf = win_buf[-need:]
                last_push = now_m
            if len(win_buf) < need:
                time.sleep(1 / 60)
                continue
            if offsets:
                base = len(win_buf) - 1
                pick = [win_buf[max(0, min(base, base + o))] for o in offsets]
            else:
                pick = win_buf[-window_n:]
            x = np.concatenate(
                [cv2.cvtColor(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA),
                              cv2.COLOR_BGR2RGB) for f in pick],
                axis=2,
            )
            t_inf = time.perf_counter()
            with torch.no_grad():
                xt = torch.from_numpy(x).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)
                prob = torch.sigmoid(net(xt)).squeeze(0).cpu().numpy()
            inf_ms = (time.perf_counter() - t_inf) * 1000
            n_sent += 1

            keys = [ACTION_KEYS[ACTIONS[i]] for i, p in enumerate(prob) if p >= a.thr]
            # 每 0.5s 无条件重发：游戏失焦会自动松键，光靠"变化才发"会以为还按着
            if time.monotonic() - last_send >= 0.5:
                keys_changed = True
            else:
                keys_changed = keys != hold
            if keys_changed:
                if not a.dry:
                    try:
                        b.keys(keys)
                    except Exception as e:  # noqa: BLE001
                        # 常见：终端抢走前台，桥拒绝注入。自愈一次再继续。
                        if "焦点" in str(e) or "abort" in str(e).lower():
                            window.focus(hwnd)
                            time.sleep(0.05)
                            try:
                                b.keys(keys)
                                send_fail = 0
                            except Exception as e2:  # noqa: BLE001
                                send_fail += 1
                                if send_fail in (1, 30, 300):
                                    print(f"[注入失败x{send_fail}] {e2} | fg={window.is_foreground(hwnd)}")
                        else:
                            send_fail += 1
                hold = keys
                last_send = time.monotonic()
            for i, p in enumerate(prob):
                duty[ACTIONS[i]] += int(p >= a.thr)
            if logf:
                logf.write(json.dumps({"t": round(time.monotonic() - t0, 3), "inf_ms": round(inf_ms, 2),
                                       "prob": [round(float(p), 3) for p in prob], "keys": keys}) + "\n")

            nxt += 1.0 / a.hz
            sl = nxt - time.monotonic()
            if sl > 0:
                time.sleep(sl)
            else:
                nxt = time.monotonic()
    except KeyboardInterrupt:
        print("\n[中断]")
    finally:
        try:
            b.release()
            b.close()
        except Exception:  # noqa: BLE001
            pass
        cap.close()
        if logf:
            logf.close()

    el = time.monotonic() - t0
    print(f"\n推理 {n_sent} 次 / {el:.1f}s = {n_sent / el:.1f} Hz")
    print("占空比", {k: round(v / max(n_sent, 1), 2) for k, v in duty.items()})
    print(f"注入失败 {send_fail} 次")
    print(f"主循环 {iters if 'iters' in dir() else -1} 次，跳过 {skips if 'skips' in dir() else -1} 次，"
          f"采集帧 {cap.n}，采集异常 {cap.errs} {cap.last_err}")
    if cap.errs:
        print(f"采集异常 {cap.errs} 次，最后一次: {cap.last_err}")


if __name__ == "__main__":
    main()
