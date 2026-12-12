"""路面分割离线验证：种子区域生长（不依赖车道线）。

思路：车永远在路面上 -> 取车身两侧底部像素做种子，按 Lab 颜色距离生长，
取最大连通域（必须触底），再看前瞻带质心是否稳定、是否真的贴着路。

    python -m tools.road_probe                        # 出 9 图拼贴
    python -m tools.road_probe --demo demo5_021640 --n 12
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np


def road_mask(img: np.ndarray, tol: int = 22) -> tuple[np.ndarray, float | None]:
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)

    # 种子：车身左右两侧、靠近底部（避开车身本身）
    seeds = []
    for fx in (0.30, 0.70):
        for fy in (0.86, 0.90):
            x, y = int(w * fx), int(h * fy)
            seeds.append(lab[y - 4:y + 4, x - 4:x + 4].reshape(-1, 3).mean(axis=0))
    ref = np.mean(seeds, axis=0)

    dist = np.abs(lab - ref).sum(axis=2)
    m = (dist < tol).astype(np.uint8)

    # 梯形先验：近处宽、远处窄（路一定在这个锥形里），排除两侧广告牌/货柜
    trap = np.zeros_like(m)
    cv2.fillPoly(trap, [np.array([
        [int(w * 0.02), int(h * 0.99)],
        [int(w * 0.98), int(h * 0.99)],
        [int(w * 0.60), int(h * 0.46)],
        [int(w * 0.40), int(h * 0.46)],
    ], np.int32)], 1)
    m &= trap

    # 只保留触底的连通域（车所在那块路面）
    n, lab_img = cv2.connectedComponents(m, connectivity=8)
    if n <= 1:
        return m, None
    bottom = set(lab_img[int(h * 0.97) - 1:].ravel()) - {0}
    keep = np.zeros_like(m)
    for k in bottom:
        keep |= (lab_img == k).astype(np.uint8)
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    y0, y1 = int(h * 0.55), int(h * 0.78)
    band = keep[y0:y1]
    if band.mean() < 0.05:
        return keep, None
    xs = np.nonzero(band)[1]
    return keep, float(xs.mean()) / w * 1280.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default="demo5_021640")
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--tol", type=int, default=22)
    a = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    from qqracing.vision.ui import race_score

    allfs = sorted(glob.glob(str(root / "data" / "demos" / a.demo / "frames" / "*.jpg")))
    fs = [f for f in allfs if race_score(cv2.imread(f)) > 0.8]   # 只取比赛帧
    if not fs:
        raise SystemExit(f"没有比赛帧: {a.demo}")
    idx = [int((len(fs) - 1) * i / max(1, a.n - 1)) for i in range(a.n)]
    rows, cells = [], []
    for i in idx:
        img = cv2.imread(fs[i])
        mask, cx = road_mask(img, a.tol)
        vis = img.copy()
        vis[mask > 0] = (vis[mask > 0] * 0.4 + np.array([0, 180, 255]) * 0.6).astype(np.uint8)
        if cx is not None:
            x = int(cx / 1280 * img.shape[1])
            cv2.line(vis, (x, int(img.shape[0] * 0.55)), (x, int(img.shape[0] * 0.78)), (0, 0, 255), 3)
            cv2.putText(vis, f"cx={cx:.0f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 2)
        else:
            cv2.putText(vis, "NO ROAD", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 2)
        cells.append(cv2.resize(vis, (426, 266)))
        if len(cells) % 3 == 0:
            rows.append(np.hstack(cells[-3:]))
    out = root / "data" / "frames" / f"road_probe_{a.demo}.jpg"
    cv2.imwrite(str(out), np.vstack(rows))
    print("输出", out)


if __name__ == "__main__":
    main()
