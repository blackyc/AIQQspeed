"""控制器装配 + 跑圈执行器。

    python -m tools.drive_ctl --target 90 --secs 120 --auto-start

唯一入口，安全第一：守卫判定不在比赛 -> 全部按键释放。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=90.0, help="目标速度 km/h")
    ap.add_argument("--secs", type=float, default=120.0, help="最长运行秒数")
    ap.add_argument("--thresh", type=float, default=0.30, help="弯强阈值")
    ap.add_argument("--auto-start", action="store_true")
    ap.add_argument("--wait-go", type=float, default=25.0)
    ap.add_argument("--capture", default=None, help="每 1s 存一帧的目录")
    ap.add_argument("--rec", default=None, help="记录 jsonl 路径")
    a = ap.parse_args()

    from qqracing.bridge.client import Bridge
    from qqracing.control.state_guard import Guard
    from qqracing.control.steering import Steering, SteeringParams
    from qqracing.control.throttle import StuckGuard, Throttle, ThrottleParams
    from qqracing.game import window
    from qqracing.vision.capture import enable_dpi_awareness
    from qqracing.vision.road_map import analyze as map_analyze
    from qqracing.vision.speed_ocr import load_templates, read_speed
    from qqracing.vision.ui import detect

    enable_dpi_awareness()
    tpl = load_templates()
    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("游戏未运行")
    window.focus(hwnd)
    time.sleep(0.3)

    b = Bridge()
    b.connect()
    b.clear_stop()
    b.release()

    guard = Guard()
    steer = Steering(SteeringParams(thresh=a.thresh))
    thr = Throttle(ThrottleParams(target=a.target))
    stuck = StuckGuard()

    if a.auto_start:
        from qqracing.race import BTN_START

        b.click(*BTN_START)
        print("已点开始 ...")

    # 起步：一直踩油门，速度>5 视为 GO
    t_end = time.monotonic() + a.wait_go
    while time.monotonic() < t_end:
        b.keys(["UP"])
        img, _ = b.grab(scale=1.0)
        if (read_speed(img, tpl).value or 0) > 5:
            print("GO")
            break
        time.sleep(0.05)

    rec = Path(a.rec) if a.rec else ROOT / "data" / "logs" / f"ctl_{time.strftime('%H%M%S')}.jsonl"
    rec.parent.mkdir(parents=True, exist_ok=True)
    logf = rec.open("w", encoding="utf-8")
    cap_dir = ROOT / a.capture if a.capture else None
    if cap_dir:
        cap_dir.mkdir(parents=True, exist_ok=True)
    next_cap = 0.0
    t0 = time.monotonic()
    prev = None
    n = 0
    releases = 0
    try:
        while time.monotonic() - t0 < a.secs:
            img, _ = b.grab(scale=1.0)
            now = time.monotonic()
            phase = detect(img, prev)
            prev = img
            active = guard.update(phase.name, now)
            v = read_speed(img, tpl).value
            feat = map_analyze(img)

            if not active:
                b.release()
                releases += 1
                if guard.exited_at and now - guard.exited_at > 1.2:
                    print("比赛结束，停止")
                    break
                time.sleep(0.05)
                continue

            keys = []
            if thr.update(v):
                keys.append("UP")
            d = steer.update(feat, now)
            if d:
                keys.append(d)
            if stuck.update(v, now):
                print(f"卡墙 -> R（第 {stuck.resets} 次）")
                b.tap("R", 0.08)
                steer.reset()
                time.sleep(0.6)
            b.keys(keys)

            logf.write(json.dumps({"t": round(now - t0, 3), "v": v, "keys": keys,
                                   "turn": feat.turn, "str": round(feat.strength, 2),
                                   "reach": round(feat.reach, 2)}) + "\n")
            n += 1
            if cap_dir and now - t0 >= next_cap:
                cv2.imwrite(str(cap_dir / f"{int((now - t0) * 1000):06d}_{v if v is not None else 'x'}.jpg"),
                            img, [cv2.IMWRITE_JPEG_QUALITY, 75])
                next_cap += 1.0
            time.sleep(0.005)
    except KeyboardInterrupt:
        print("[中断]")
    finally:
        b.release()
        b.close()
        logf.close()

    print(f"循环 {n} 帧 | 目标 {a.target} | 复位 {stuck.resets} 次 | 非比赛释放 {releases} 次")
    print(f"记录 {rec}")


if __name__ == "__main__":
    main()
