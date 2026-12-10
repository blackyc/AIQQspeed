"""学习赛道：新开一局，只用固定按键跑，按时间抓帧，用于判断赛道走向。"""
import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qqracing.bridge.client import Bridge
from qqracing.race import in_race, leave_race, start_race
from qqracing.vision.capture import enable_dpi_awareness

enable_dpi_awareness()

ap = argparse.ArgumentParser()
ap.add_argument("--keys", default="UP")
ap.add_argument("--dur", type=float, default=15.0)
ap.add_argument("--fps", type=float, default=3.0)
ap.add_argument("--fresh", action="store_true")
a = ap.parse_args()

KEYS = [k.strip().upper() for k in a.keys.split(",") if k.strip()]
out = ROOT / "data" / "captures" / time.strftime(f"study_{a.keys.replace(',', '+')}_%H%M%S")
out.mkdir(parents=True, exist_ok=True)

b = Bridge()
b.connect()
print("in_race:", in_race(b))
if a.fresh and in_race(b):
    print("leave:", leave_race(b))
if not in_race(b):
    print("start...")
    start_race(b, key=KEYS[0])
else:
    b.focus()
b.release()
b.keys(KEYS)
t0 = time.monotonic()
i = 0
try:
    while time.monotonic() - t0 < a.dur:
        img, t = b.grab()
        cv2.imwrite(str(out / f"{i:03d}_{time.monotonic() - t0:05.2f}.png"), img)
        i += 1
        time.sleep(max(0, 1.0 / a.fps - 0.03))
finally:
    b.release()
    b.close()
print("frames", i, "dir", out)
