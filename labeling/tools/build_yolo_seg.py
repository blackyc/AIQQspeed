"""把 road 标注（可能一张多个多边形）合并后导出 YOLO 分割数据集。

SAM 每次点击都会生成一个对象，所以一张图常有 2~8 个 road 多边形。
这里先 union 成掩码，再取外轮廓 -> 简化多边形，保证每张图是"一整条路"。

    python -m labeling.tools.build_yolo_seg --val 0.15
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LB = ROOT / "labeling" / "dataset" / "labels"
IMG = ROOT / "labeling" / "dataset" / "images"
OUT = ROOT / "labeling" / "dataset" / "derived" / "seg"


def road_polygons(d: dict, w: int, h: int) -> list[list[tuple[float, float]]]:
    shapes = [s for s in d.get("shapes", []) if s.get("label") == "road" and len(s.get("points", [])) >= 3]
    if not shapes:
        return []
    m = np.zeros((h, w), np.uint8)
    for s in shapes:
        cv2.fillPoly(m, [np.array(s["points"], np.intp)], 1)
    # 补洞 + 去掉毛刺，再取外轮廓
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:2]:
        if cv2.contourArea(c) < 3000:
            continue
        ap = cv2.approxPolyDP(c, 2.5, True).reshape(-1, 2).astype(float)
        if len(ap) >= 3:
            out.append([(float(x) / w, float(y) / h) for x, y in ap])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    items = []
    for img in sorted(IMG.glob("*.jpg")):
        js = LB / f"{img.stem}.json"
        if not js.exists():
            continue
        d = json.loads(js.read_text(encoding="utf-8"))
        h, w = d.get("imageHeight"), d.get("imageWidth")
        polys = road_polygons(d, w, h)
        if polys:
            items.append((img, polys))
    print(f"可用 {len(items)} 张")

    rng = random.Random(a.seed)
    rng.shuffle(items)
    n_val = max(1, int(len(items) * a.val))
    splits = {"val": items[:n_val], "train": items[n_val:]}

    if OUT.exists():
        shutil.rmtree(OUT)
    for sp, rows in splits.items():
        (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for img, polys in rows:
            shutil.copy2(img, OUT / "images" / sp / img.name)
            lines = []
            for poly in polys:
                pts = " ".join(f"{x:.6f} {y:.6f}" for x, y in poly)
                lines.append(f"0 {pts}")
            (OUT / "labels" / sp / f"{img.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        print(f"  {sp}: {len(rows)} 张")

    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: road\n",
        encoding="utf-8")
    print("配置:", OUT / "data.yaml")


if __name__ == "__main__":
    main()
