"""把游戏退回房间（最多重试 3 次，一旦回到房间立刻停手，避免多退一次掉大厅）。

    python -m tools.back_to_room
    python -m tools.back_to_room --in-race-check
"""
from __future__ import annotations

import argparse
import time

from qqracing.bridge.client import Bridge
from qqracing.game import window
from qqracing.vision.obs import ObsGrabber
from qqracing.vision.ui import detect

BTN_LEAVE = (764, 403)
BTN_CONFIRM = (543, 505)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--wait", type=float, default=5.0)
    a = ap.parse_args()

    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("游戏未运行")
    with Bridge() as b, ObsGrabber(backend="vcam", size=(1280, 800)) as g:
        b.clear_stop()
        for i in range(a.tries):
            ph = detect(g.grab().image)
            print(f"[{i}] 当前 {ph}")
            if ph.name == "room":
                print("已在房间")
                return
            window.focus(hwnd)
            time.sleep(0.3)
            b.tap("ESC", 0.08)
            time.sleep(1.3)
            b.click(*BTN_LEAVE)
            time.sleep(1.3)
            b.click(*BTN_CONFIRM)
            time.sleep(a.wait)
        ph = detect(g.grab().image)
        print("结果", ph)
        if ph.name != "room":
            raise SystemExit("没回到房间，请手动处理")


if __name__ == "__main__":
    main()
