"""观测跑：点「开始游戏」后连续录 90s，不做阶段判断，用于标定时间线。

    python -m tools.observe_run --secs 90 --hz 2

产出：data/runs/obs_<ts>/frames/*.jpg + 一张 contact_sheet.jpg（带时间戳的宫格图），
便于一次性看清 跳舞 -> 倒计时 -> 发车 -> 跑圈 -> 结算 的边界时刻。
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from qqracing.bridge.client import Bridge
from qqracing.game import window
from qqracing.race import BTN_START
from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.obs import ObsGrabber

DATA = Path(__file__).resolve().parent.parent / "data"


def sheet(frames: list[tuple[float, np.ndarray]], cols: int = 6, cell=(320, 200)) -> np.ndarray:
    rows = (len(frames) + cols - 1) // cols
    cw, ch = cell
    canvas = np.zeros((rows * ch, cols * cw, 3), np.uint8)
    for i, (t, img) in enumerate(frames):
        r, c = divmod(i, cols)
        thumb = cv2.resize(img, (cw, ch))
        cv2.putText(thumb, f"{t:.1f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        canvas[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = thumb
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=90)
    ap.add_argument("--hz", type=float, default=2)
    ap.add_argument("--key", default="UP")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    enable_dpi_awareness()
    if not window.find_window():
        raise SystemExit("游戏未运行")
    out = DATA / "runs" / ("obs_" + (a.tag or time.strftime("%H%M%S")))
    (out / "frames").mkdir(parents=True, exist_ok=True)

    thumbs: list[tuple[float, np.ndarray]] = []
    with ObsGrabber(backend="vcam", size=(1280, 800)) as g, Bridge() as b:
        b.focus()
        b.release()
        b.click(*BTN_START)
        t0 = time.monotonic()
        nxt = 0.0
        while time.monotonic() - t0 < a.secs:
            el = time.monotonic() - t0
            b.keys([a.key])           # 全程保持加速，确保 GO 后立刻响应
            img = g.grab().image
            if el >= nxt:
                p = out / "frames" / f"{el:06.2f}.jpg"
                cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
                thumbs.append((el, img))
                nxt = el + 1.0 / a.hz
        b.release()

    cv2.imwrite(str(out / "contact_sheet.jpg"), sheet(thumbs))
    print(f"{len(thumbs)} 帧 -> {out}")
    print(f"宫格图 {out / 'contact_sheet.jpg'}")


if __name__ == "__main__":
    main()
