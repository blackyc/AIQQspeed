"""从采集产物抽帧到 dataset/images：只留赛道帧、自动去重。

    python -m labeling.tools.export_frames --runs 3 --per-run 40
    python -m labeling.tools.export_frames --all --per-run 60 --dedup 6
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from qqracing.vision.ui import detect  # noqa: E402

RUNS = ROOT / "data" / "runs"
OUT = Path(__file__).resolve().parents[1] / "dataset" / "images"


def frame_files(run: Path) -> list[Path]:
    f = run / "frames"
    if not f.is_dir():
        return []
    exts = ("*.jpg", "*.png")
    files: list[Path] = []
    for e in exts:
        files += list(f.glob(e))
    return sorted(files)


def pick(run: Path, want: int, dedup: float, only_race: bool) -> list[Path]:
    """按时间均匀抽样，并用帧差去重（相邻保留帧必须差异 > dedup）。"""
    files = frame_files(run)
    if not files:
        return []
    kept: list[Path] = []
    last_img = None
    stride = max(1, len(files) // (want * 4))     # 先粗抽，够再精筛
    for p in files[::stride]:
        img = cv2.imread(str(p))
        if img is None:
            continue
        if only_race and detect(img).name != "race":
            continue
        if last_img is not None and img.shape == last_img.shape:
            if float(cv2.absdiff(img, last_img).mean()) < dedup:
                continue
        kept.append(p)
        last_img = img
        if len(kept) >= want:
            break
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3, help="取最近 N 个 run")
    ap.add_argument("--all", action="store_true", help="全部 run")
    ap.add_argument("--per-run", type=int, default=40)
    ap.add_argument("--dedup", type=float, default=4.0, help="帧差小于此值视为重复")
    ap.add_argument("--keep-all-phases", action="store_true", help="不过滤非赛道帧")
    ap.add_argument("--clean", action="store_true", help="先清空 dataset/images")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if a.clean:
        for p in OUT.glob("*"):
            p.unlink()
        print("已清空 dataset/images")

    runs = sorted([d for d in RUNS.iterdir() if d.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    if not a.all:
        runs = runs[: a.runs]

    total = 0
    for run in runs:
        got = pick(run, a.per_run, a.dedup, not a.keep_all_phases)
        if not got:
            print(f"{run.name}: 无可用帧")
            continue
        for p in got:
            dst = OUT / f"{run.name}_{p.stem}.jpg"
            if dst.exists():
                continue
            img = cv2.imread(str(p))
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        total += len(got)
        print(f"{run.name}: {len(got)} 张")
    print(f"\n合计 {total} 张 -> {OUT}")
    n = len(list(OUT.glob("*.jpg")))
    print(f"目录现有 {n} 张待标注")


if __name__ == "__main__":
    main()
