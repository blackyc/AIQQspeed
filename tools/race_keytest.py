"""赛道内输入实测：验证加速/转向/漂移在真实比赛中能否注入并生效。

前提：已经手动进入赛道（房间/匹配界面是鼠标驱动，键盘无绑定）。

    python -m tools.race_keytest                 # 默认测 加速 -> 转向 -> 漂移
    python -m tools.race_keytest --only UP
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

OUT = Path(__file__).resolve().parent.parent / "data" / "frames" / "race"


def grab(g) -> np.ndarray:
    return g.grab().image


def motion(g, secs: float, hz: float = 15) -> tuple[float, np.ndarray]:
    """采集一段时长的画面运动能量（相邻帧差均值）。"""
    t0 = time.perf_counter()
    prev = grab(g)
    diffs = []
    last = prev
    n = max(2, int(secs * hz))
    while time.perf_counter() - t0 < secs:
        time.sleep(1 / hz)
        cur = grab(g)
        diffs.append(float(cv2.absdiff(prev, cur).mean()))
        prev = cur
        last = cur
        if len(diffs) >= n:
            break
    return float(np.mean(diffs)), last


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="只测某个键，如 UP")
    ap.add_argument("--hold", type=float, default=2.0)
    a = ap.parse_args()

    enable_dpi_awareness()
    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("游戏未运行")

    cases = [("UP", "加速"), ("RIGHT", "右转"), ("LEFT", "左转"), ("SHIFT", "漂移"),
             ("DOWN", "减速")]
    if a.only:
        cases = [c for c in cases if c[0] == a.only.upper()] or [(a.only.upper(), "自定义")]

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with ObsGrabber(backend="vcam", size=(1280, 800)) as g, Bridge() as b:
        print("bridge admin:", b.info().get("is_admin"), "focus:", b.focus())
        time.sleep(0.5)

        base, base_img = motion(g, 1.0)
        print(f"静默基线运动能量 = {base:.2f}")

        for key, label in cases:
            before = grab(g)
            t0 = time.perf_counter()
            b.keys([key])
            held, held_img = motion(g, a.hold)
            b.release()
            time.sleep(0.4)
            after = grab(g)
            delta = float(cv2.absdiff(before, after).mean())
            rows.append({
                "key": key, "label": label,
                "motion_held": round(held, 2),
                "ratio_vs_idle": round(held / base, 2) if base > 0.01 else None,
                "delta_after": round(delta, 2),
                "hold_ms": round((time.perf_counter() - t0) * 1000),
                "landed": held > max(base * 2.0, base + 2.0),
            })
            cv2.imwrite(str(OUT / f"{key}_held.png"), held_img)
            print(f"{key:<6}({label}) 持键运动={held:6.2f} 基线={base:5.2f} "
                  f"比值={rows[-1]['ratio_vs_idle']} -> {'生效' if rows[-1]['landed'] else '无响应'}")

        print("\n" + json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
