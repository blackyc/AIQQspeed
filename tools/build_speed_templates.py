"""自举速度数字模板：从演示帧里聚出字形，人工标一次，之后稳定出数。

流程：
1. 抽样若干帧，切出 HUD 速度区，连通域取字形，归一化到 20x28。
2. KMeans 聚成 K 类（默认 11：0-9 + 可能的噪声类）。
3. 输出拼图 data/tmp/speed_clusters.png（每类一行，带编号）供人工看。
4. 人工把编号->数字写成 labels.json（例：{"0":"2","1":"8",...}），或直接用 --labels 传入。
5. 生成 data/models/speed_digits.npz（labels + 每个类的平均模板）。

用法：
    python -m tools.build_speed_templates --frames 400
    # 看 data/tmp/speed_clusters.png，然后：
    python -m tools.build_speed_templates --labels 0=2,1=8,2=0,...
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np

from qqracing.vision.speed_ocr import GLYPH, ROI, crop_roi, normalize, segment

ROOT = Path(__file__).resolve().parent.parent


def collect(frames_per_demo: int = 60, demo_glob: str = "demo*") -> tuple[np.ndarray, list[np.ndarray]]:
    glyphs, samples = [], []
    for d in sorted((ROOT / "data" / "demos").glob(demo_glob)):
        if not d.is_dir():
            continue
        fs = sorted((d / "frames").glob("*.jpg"))
        if not fs:
            continue
        step = max(1, len(fs) // frames_per_demo)
        for p in fs[::step][:frames_per_demo]:
            img = cv2.imread(str(p))
            if img is None:
                continue
            if img.shape[:2] != (800, 1280):
                img = cv2.resize(img, (1280, 800))
            roi, _ = crop_roi(img)
            boxes = segment(roi)
            for b in boxes:
                glyphs.append(normalize(roi, b))
            samples.append(img)
    if not glyphs:
        raise SystemExit("没抽到字形：检查 ROI 是否与该版本 HUD 对齐")
    return np.stack(glyphs), samples


def montage(glyphs: np.ndarray, assign: np.ndarray, k: int, out: Path, per_row: int = 24) -> None:
    gw, gh = GLYPH
    scale = 3
    rows = []
    for c in range(k):
        idx = np.flatnonzero(assign == c)[:per_row]
        row = np.zeros((gh * scale, max(1, per_row) * gw * scale + 60, 3), np.uint8)
        cv2.putText(row, f"#{c}", (4, gh * scale // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        for j, i in enumerate(idx):
            g = (glyphs[i] * 255).astype(np.uint8)
            g = cv2.resize(g, (gw * scale, gh * scale), interpolation=cv2.INTER_NEAREST)
            x = 55 + j * gw * scale
            row[:, x : x + gw * scale] = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        rows.append(row)
    width = max(r.shape[1] for r in rows)
    sheet = np.zeros((gh * scale * k, width, 3), np.uint8)
    for i, r in enumerate(rows):
        sheet[i * gh * scale : (i + 1) * gh * scale, : r.shape[1]] = r
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60, help="每段演示抽多少帧")
    ap.add_argument("--k", type=int, default=11, help="聚类数")
    ap.add_argument("--labels", default=None, help="形如 0=2,1=8；不给则只输出拼图")
    ap.add_argument("--out", default="data/models/speed_digits.npz")
    a = ap.parse_args()

    glyphs, _ = collect(a.frames)
    print(f"采集字形 {len(glyphs)} 个，尺寸 {glyphs.shape}")

    X = glyphs.reshape(len(glyphs), -1).astype(np.float32)
    from sklearn.cluster import KMeans  # 只在构建模板时需要

    km = KMeans(n_clusters=a.k, n_init=4, random_state=0).fit(X)
    assign = km.labels_
    montage(glyphs, assign, a.k, ROOT / "data" / "tmp" / "speed_clusters.png")
    counts = np.bincount(assign, minlength=a.k)
    print("每类样本数:", counts.tolist())
    print("拼图: data/tmp/speed_clusters.png")

    if not a.labels:
        return
    mapping = {}
    for part in a.labels.split(","):
        if "=" in part:
            cid, digit = part.split("=", 1)
            mapping[int(cid)] = digit.strip()
    labels, temps = [], []
    for cid, digit in sorted(mapping.items()):
        idx = np.flatnonzero(assign == cid)
        if idx.size == 0:
            continue
        tem = glyphs[idx].mean(axis=0).astype(np.float32)
        labels.append(digit)
        temps.append(tem)
    if not labels:
        raise SystemExit("labels 解析为空")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, labels=np.array(labels), templates=np.stack(temps))
    (ROOT / "data" / "models" / "speed_digits_labels.json").write_text(
        json.dumps({"mapping": mapping, "counts": counts.tolist()}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"模板已写入 {out}：{list(zip(labels, [int(np.flatnonzero(assign == c).size) for c in sorted(mapping)]))}")


if __name__ == "__main__":
    main()
