"""从 X-AnyLabeling 标注导出 YOLO 检测数据集（只取驾驶相关的两类）。

现状：81 个 json，其中真标注（≥2 个形状）29 张，含 road 26 张、car_self 28 张。
其余自由标签（按键指示/时间/特效/地标）不属于检测目标，这里忽略。

    python -m labeling.tools.build_yolo_det --val 0.2
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
LB = ROOT / "labeling" / "dataset" / "labels"
OUT = ROOT / "labeling" / "dataset" / "derived" / "det"
CLASSES = ["road", "car_self"]


def bbox_of(shape: dict) -> tuple[float, float, float, float]:
    pts = shape["points"]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    items = []
    for js in sorted(LB.glob("*.json")):
        d = json.loads(js.read_text(encoding="utf-8"))
        shapes = d.get("shapes", [])
        keep = [s for s in shapes if s.get("label") in CLASSES]
        if not keep:
            continue
        img = (LB / d["imagePath"].replace("\\", "/")).resolve()
        if not img.exists():
            continue
        w, h = d.get("imageWidth"), d.get("imageHeight")
        lines = []
        for s in keep:
            x0, y0, x1, y1 = bbox_of(s)
            cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
            bw, bh = (x1 - x0) / w, (y1 - y0) / h
            if bw <= 0.01 or bh <= 0.01:
                continue
            lines.append(f"{CLASSES.index(s['label'])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        if lines:
            items.append((img, lines))

    # 同一张图可能被多个 json 引用，按图去重（取标注行数多的那份）
    uniq: dict[Path, list[str]] = {}
    for img, lines in items:
        if img not in uniq or len(lines) > len(uniq[img]):
            uniq[img] = lines
    items = list(uniq.items())
    print(f"可用图片 {len(items)} 张（去重后）")

    rng = random.Random(a.seed)
    rng.shuffle(items)
    n_val = max(1, int(len(items) * a.val))
    splits = {"val": items[:n_val], "train": items[n_val:]}

    if OUT.exists():
        shutil.rmtree(OUT)
    for sp, rows in splits.items():
        (OUT / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for img, lines in rows:
            dst = OUT / "images" / sp / img.name
            shutil.copy2(img, dst)
            (OUT / "labels" / sp / f"{img.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        print(f"  {sp}: {len(rows)} 张")

    yaml = OUT / "data.yaml"
    yaml.write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)),
        encoding="utf-8")
    print("数据配置:", yaml)


if __name__ == "__main__":
    main()
