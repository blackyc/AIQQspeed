"""批量机制实验：每个变体都重新开一局，保证起点干净。

用法：
    python -m tools.mech_suite --variants q_drift shift_drift both_drift
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCRIPTS = {
    "baseline": "UP:3000",
    "q_drift": "UP:2500,UP+Q:600,UP:1500",
    "shift_drift": "UP:2500,UP+SHIFT:600,UP:1500",
    "both_drift": "UP:2500,UP+Q+SHIFT:600,UP:1500",
    "q_drift_short": "UP:2500,UP+Q:300,UP:1500",
    "q_then_w": "UP:2500,UP+Q:600,UP+W:120,UP:1200",
    "both_then_w": "UP:2500,UP+Q+SHIFT:600,UP+W:120,UP:1200",
    "e_item": "UP:2000,UP+E:200,UP:800",
    "ctrl_item": "UP:2000,UP+CTRL:200,UP:800",
    "dual_item": "UP:2000,UP+E+CTRL:200,UP:800",
}


def ensure_race(b) -> None:
    from qqracing.race import in_race, leave_race

    if in_race(b):
        leave_race(b)
        time.sleep(0.8)
    b.click(266, 22)
    time.sleep(1.8)
    b.click(830, 214)
    time.sleep(0.35)
    b.call(cmd="task", task="type_text", params={"text": "老街管道"})
    time.sleep(1.1)
    b.click(875, 244)
    time.sleep(1.1)
    b.click(583, 600)
    time.sleep(2.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["baseline", "q_drift", "shift_drift", "both_drift"])
    a = ap.parse_args()

    from qqracing.bridge.client import Bridge

    b = Bridge()
    b.connect()
    for v in a.variants:
        if v not in SCRIPTS:
            print(f"跳过未知变体 {v}")
            continue
        print(f"\n=== {v} ===")
        b.focus()
        ensure_race(b)
        cmd = [sys.executable, "-m", "tools.probe_mechanics", "--script", SCRIPTS[v], "--tag", v, "--auto-start"]
        out = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=240)
        tail = [l for l in out.stdout.splitlines() if l.startswith("  ") or "GO" in l or "段" in l]
        print("\n".join(tail[-6:]) if tail else out.stdout[-400:])
        if out.returncode != 0:
            print("stderr:", out.stderr[-400:])
        time.sleep(1.0)
    b.close()


if __name__ == "__main__":
    main()
