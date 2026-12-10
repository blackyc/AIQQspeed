"""一次完整尝试：确保在比赛中 -> 视觉策略跑 --dur 秒 -> 存帧与日志。"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qqracing.bridge.client import Bridge
from qqracing.policies import Params, RoadFollower
from qqracing.race import ensure_race, leave_race
from qqracing.vision.capture import enable_dpi_awareness

enable_dpi_awareness()

ap = argparse.ArgumentParser()
ap.add_argument("--dur", type=float, default=45.0)
ap.add_argument("--fps", type=float, default=15.0)
ap.add_argument("--save-every", type=float, default=2.0)
ap.add_argument("--dz", type=float, default=0.10)
ap.add_argument("--wall-x", type=float, default=0.20)
ap.add_argument("--narrow", type=float, default=0.38)
ap.add_argument("--bend", type=float, default=0.30)
ap.add_argument("--fresh", action="store_true", help="先退出当前比赛再重开")
ap.add_argument("--rmdir", default="")
a = ap.parse_args()

run_dir = ROOT / "data" / "runs" / (a.rmdir or time.strftime("try_%H%M%S"))
run_dir.mkdir(parents=True, exist_ok=True)
log = open(run_dir / "log.jsonl", "w", encoding="utf-8")

b = Bridge()
b.connect()
print("admin", b.info()["is_admin"], "focus", b.focus())
if a.fresh:
    print("leave", leave_race(b))
print("ensure_race", ensure_race(b))

pol = RoadFollower(Params(dz=a.dz, wall_x=a.wall_x, narrow_w=a.narrow, bend_r=a.bend))
t0 = time.monotonic()
next_save = 0.0
n = 0
try:
    while time.monotonic() - t0 < a.dur:
        img, t = b.grab(scale=0.5)
        keys, snap = pol.keys(img)
        b.keys(keys)
        el = time.monotonic() - t0
        log.write(json.dumps({"n": n, "t": round(el, 3), "keys": keys, **snap}, ensure_ascii=False) + "\n")
        if el >= next_save:
            b.shot(str(run_dir / f"{n:05d}_{el:05.2f}.png"))
            next_save += a.save_every
        n += 1
        time.sleep(max(0, 1.0 / a.fps - 0.006))
except Exception as e:
    print("ABORT", type(e).__name__, e)
finally:
    b.release()
    b.shot(str(run_dir / "end.png"))
    b.close()
    log.close()
print("frames", n, "dir", run_dir)
