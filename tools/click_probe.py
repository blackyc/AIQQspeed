"""鼠标注入探针：验证提权桥的点击能否作用于游戏 UI。

    python -m tools.click_probe --x 119 --y 23

坐标是游戏客户区坐标（左上角为 0,0），与 1280x800 的采集帧一一对应。
判据同键盘探针：与大厅动画噪声基线比较，必须显著超过才算生效。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from qqracing.bridge.client import Bridge
from qqracing.game import window
from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.obs import ObsGrabber

OUT = Path(__file__).resolve().parent.parent / "data" / "frames" / "input"


def grab(g, n: int = 3) -> np.ndarray:
    img = None
    for _ in range(n):
        img = g.grab().image
        time.sleep(0.05)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--tag", default="click")
    ap.add_argument("--gap", type=float, default=0.6)
    a = ap.parse_args()

    enable_dpi_awareness()
    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("游戏未运行")
    info = {"client_xy": [a.x, a.y], "focused": window.focus(hwnd),
            "foreground": window.is_foreground(hwnd)}

    g = ObsGrabber(backend="vcam", size=(1280, 800))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        n0 = grab(g)
        time.sleep(a.gap)
        n1 = grab(g)
        noise = float(cv2.absdiff(n0, n1).mean())

        before = grab(g)
        with Bridge() as b:
            info["bridge_admin"] = b.info().get("is_admin")
            b.click(a.x, a.y)
        time.sleep(a.gap)
        after = grab(g)
    finally:
        g.close()

    diff = float(cv2.absdiff(before, after).mean())
    thr = max(1.5, noise * 3.0)
    cv2.imwrite(str(OUT / f"{a.tag}_before.png"), before)
    cv2.imwrite(str(OUT / f"{a.tag}_after.png"), after)
    cv2.imwrite(str(OUT / f"{a.tag}_diff.png"), cv2.absdiff(before, after) * 4)
    info.update({"noise": round(noise, 3), "diff": round(diff, 3),
                 "ratio": round(diff / noise, 2) if noise > 0.01 else None,
                 "landed": diff > thr})
    print(json.dumps(info, ensure_ascii=False, indent=2))
    print("\n=> 点击生效" if info["landed"] else "\n=> 点击无响应（鼠标被拦 / 该位置无控件）")


if __name__ == "__main__":
    main()
