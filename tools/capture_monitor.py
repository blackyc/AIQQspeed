"""采集健康监控：跑一段时间，统计脏帧率与原因分布，落盘可疑帧。

    python -m tools.capture_monitor --secs 20
    python -m tools.capture_monitor --secs 20 --dump-max 20
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import cv2
import numpy as np

from qqracing.game import window
from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.guard import CaptureGuard
from qqracing.vision.obs import ObsGrabber

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "frames" / "dirty"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=20)
    ap.add_argument("--source", default="vcam", choices=["vcam", "screenshot"])
    ap.add_argument("--size", default="1280x800")
    ap.add_argument("--dump-max", type=int, default=10)
    ap.add_argument("--log", default="data/capture_health.jsonl")
    ap.add_argument("--no-env", action="store_true", help="跳过前台/遮挡检查")
    ap.add_argument("--focus", action="store_true", help="先把游戏切到前台")
    ap.add_argument("--strict-frozen", action="store_true", help="静止即判脏（仅调试用）")
    a = ap.parse_args()
    w, h = (int(x) for x in a.size.lower().split("x"))

    enable_dpi_awareness()
    hwnd = window.find_window()
    if a.focus and hwnd:
        window.focus(hwnd)
        time.sleep(0.8)
    guard = CaptureGuard(hwnd=hwnd, expect_size=(w, h),
                         check_env=not a.no_env, frozen_hard=a.strict_frozen)
    g = ObsGrabber(backend=a.source, size=(w, h))
    logf = (ROOT / a.log)
    logf.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fh = logf.open("w", encoding="utf-8")

    reasons = collections.Counter()
    n = bad = dumped = 0
    ts: list[float] = []
    t0 = time.perf_counter()
    last = None
    try:
        while time.perf_counter() - t0 < a.secs:
            t = time.perf_counter()
            fr = g.grab()
            ts.append((time.perf_counter() - t) * 1000)
            hh = guard.check(fr)
            n += 1
            if not hh.ok:
                bad += 1
                for r in hh.reasons:
                    reasons[r] += 1
                if dumped < a.dump_max:
                    cv2.imwrite(str(OUT / f"dirty_{n:04d}_{'_'.join(hh.reasons)}.png"), fr.image)
                    dumped += 1
            fh.write(json.dumps({"i": n, "t": round(fr.t, 3), **hh.as_dict()}, ensure_ascii=False) + "\n")
            last = fr
    finally:
        g.close()
        fh.close()

    el = time.perf_counter() - t0
    dts = np.diff(np.array([0.0] + ts)) if False else None
    a_ts = np.array(ts)
    print(f"采集 {n} 帧 / {el:.1f}s = {n / el:.1f} fps | grab 平均 {a_ts.mean():.2f} ms p95 {np.percentile(a_ts, 95):.2f} ms")
    print(f"脏帧 {bad} ({bad / max(n,1) * 100:.2f}%) | 原因分布 {dict(reasons) or '无'}")
    if last is not None:
        m = guard.check(last).metrics
        print(f"末帧指标 {m}")
    print(f"日志 {logf}")
    if dumped:
        print(f"可疑帧 {dumped} 张 -> {OUT}")


if __name__ == "__main__":
    main()
