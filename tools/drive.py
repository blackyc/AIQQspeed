"""视觉跑圈：开赛 -> 等 GO -> 走廊跟随 -> 记录。

用法： python tools/drive.py --dur 45 --fps 20 --save-every 5
"""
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
from qqracing.vision.capture import enable_dpi_awareness

enable_dpi_awareness()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dur", type=float, default=45.0)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--wait", type=float, default=10.0)
    ap.add_argument("--save-every", type=float, default=4.0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--no-start", action="store_true")
    ap.add_argument("--dz", type=float, default=0.045)
    a = ap.parse_args()

    run_dir = ROOT / "data" / "runs" / time.strftime("drive_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "log.jsonl", "w", encoding="utf-8")

    b = Bridge()
    b.connect()
    print("admin", b.info()["is_admin"], "focus", b.focus())
    b.release()
    if not a.no_start:
        b.click(65, 25)
        print("start clicked")
    time.sleep(a.wait)

    # 起步前反复刷新按键，确保 GO 之后有一次真实的 keydown
    t_end = time.monotonic() + 3.0
    while time.monotonic() < t_end:
        b.release()
        b.keys(["UP"])
        time.sleep(0.25)
    print("throttle armed")

    pol = RoadFollower(Params(center_deadzone=a.dz))
    t0 = time.monotonic()
    next_save = 0.0
    n = 0
    try:
        while time.monotonic() - t0 < a.dur:
            img, t = b.grab(scale=a.scale)
            keys, snap = pol.keys(img)
            b.keys(keys)
            el = time.monotonic() - t0
            log.write(json.dumps({"n": n, "t": round(el, 3), "keys": keys, **snap}, ensure_ascii=False) + "\n")
            if el >= next_save:
                cv2.imwrite(str(run_dir / f"{n:05d}_{el:05.2f}.png"), img)
                next_save += a.save_every
            n += 1
            time.sleep(max(0, 1.0 / a.fps - 0.005))
    except Exception as e:
        print("ABORT", type(e).__name__, e)
    finally:
        b.release()
        b.shot(str(run_dir / "end.png"))
        b.close()
        log.close()
    print("frames", n, "dir", run_dir)


if __name__ == "__main__":
    main()
