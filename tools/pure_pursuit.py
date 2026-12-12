"""纯视觉基线：路面质心 + 比例转向。不训练、不学习，只靠颜色。

目的：先证明"这套采集+注入能跑完一圈"，为 BC 提供可行的自跑数据。
    路面 = 低饱和 + 中高亮度；取下方"前瞻带"的质心 x 作为转向目标。

    python -m tools.pure_pursuit --secs 120
    python -m tools.pure_pursuit --dry          # 只算不注入
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from qqracing.bridge.client import Bridge
from qqracing.game import window
from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.obs import ObsGrabber
from qqracing.vision.ui import race_score

LOOK_Y = (0.55, 0.78)      # 前瞻带（占画面高度比例）
DEADBAND = 40              # 质心死区像素（1280 宽下的容差）


def road_centroid(img: np.ndarray) -> float | None:
    h = img.shape[0]
    y0, y1 = int(h * LOOK_Y[0]), int(h * LOOK_Y[1])
    band = img[y0:y1]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    mask = ((s < 60) & (v > 70)).astype(np.uint8)
    if mask.mean() < 0.08:          # 路面太少（起飞/撞墙特写），不可信
        return None
    xs = np.nonzero(mask)[1]
    return float(xs.mean()) / max(1, band.shape[1]) * 1280.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=120)
    ap.add_argument("--kp", type=float, default=0.55, help="转向比例增益")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--auto-start", action="store_true")
    a = ap.parse_args()

    enable_dpi_awareness()
    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("游戏未运行")
    window.focus(hwnd)
    time.sleep(0.4)

    if a.auto_start:
        from qqracing.race import BTN_START

        tb = Bridge()
        tb.connect()
        tb.clear_stop()
        tb.click(*BTN_START)
        tb.close()
        print("已点开始")

    g = ObsGrabber(backend="vcam", size=(1280, 800))
    b = Bridge()
    b.connect()
    b.clear_stop()

    print(f"跑 {a.secs:.0f}s，kp={a.kp}，dry={a.dry}")
    t0 = time.time()
    hold: list[str] = []
    last = 0.0
    stuck_since = 0.0
    prev = None
    n = 0
    off_hist: list[float] = []
    try:
        while time.time() - t0 < a.secs:
            img = g.grab().image
            if race_score(img) < 0.80:
                time.sleep(0.05)
                continue
            cx = road_centroid(img)
            keys = ["UP"]
            if cx is not None:
                off = cx - 640.0
                off_hist.append(off)
                if abs(off) > DEADBAND:
                    keys.append("RIGHT" if off > 0 else "LEFT")
            if keys != hold or time.monotonic() - last > 0.5:
                try:
                    b.keys(keys)
                    hold, last = keys, time.monotonic()
                except Exception:  # noqa: BLE001
                    window.focus(hwnd)
            # 卡墙：中心区域静止 2s 且此前动过 -> R
            gray = cv2.cvtColor(img[100:520, 300:1000], cv2.COLOR_BGR2GRAY)
            if prev is not None:
                moving = float(cv2.absdiff(gray, prev).mean())
                if moving < 1.8:
                    stuck_since = stuck_since or time.monotonic()
                    if time.monotonic() - stuck_since > 2.0:
                        b.release()
                        b.tap("R", 0.06)
                        stuck_since = 0.0
                        hold = []
                        print("  [复位]")
                else:
                    stuck_since = 0.0
            prev = gray
            n += 1
            time.sleep(1 / 60)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            b.release()
            b.close()
        except Exception:  # noqa: BLE001
            pass
        g.close()

    el = time.time() - t0
    print(f"跑了 {el:.0f}s，处理 {n} 帧")
    if off_hist:
        h = np.histogram(np.array(off_hist), bins=8, range=(-320, 320))[0]
        print("横向偏差分布(左->右):", h.tolist())


if __name__ == "__main__":
    main()
