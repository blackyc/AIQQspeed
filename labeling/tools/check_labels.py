"""标注 JSON（X-AnyLabeling）质量检查。

    python -m labeling.tools.check_labels
    python -m labeling.tools.check_labels --strict   # 有错即非零退出

检查项：
  1. images / labels 配对情况
  2. 类别名是否都在 schema 内
  3. 坐标是否越界、bbox 面积是否过小
  4. 同类框重叠率
  5. 各类别实例数分布
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
IMAGES = HERE / "dataset" / "images"
LABELS = HERE / "dataset" / "labels"
SCHEMA = HERE / "schema.yaml"
W, H = 1280, 800
MIN_AREA = 32.0


def load_schema() -> dict[str, dict]:
    d = yaml.safe_load(SCHEMA.read_text(encoding="utf-8"))
    return {c["name"]: c for c in d["classes"]}


def bbox_of(shape: dict) -> tuple[float, float, float, float] | None:
    pts = shape.get("points") or []
    if len(pts) < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()

    schema = load_schema()
    imgs = {p.stem for p in IMAGES.glob("*.jpg")} | {p.stem for p in IMAGES.glob("*.png")}
    lbls = {p.stem for p in LABELS.glob("*.json")} if LABELS.is_dir() else set()

    print(f"图像 {len(imgs)} 张 | 标注 {len(lbls)} 个")
    if not imgs:
        print("dataset/images 为空，先跑 export_frames")
        return
    missing = imgs - lbls
    extra = lbls - imgs
    if missing:
        print(f"缺标注 {len(missing)} 张: {sorted(missing)[:5]}{' ...' if len(missing) > 5 else ''}")
    if extra:
        print(f"多余标注 {len(extra)} 个（无对应图）: {sorted(extra)[:5]}")

    counts = Counter()
    errors: list[str] = []
    areas: list[float] = []
    empty = 0

    for p in sorted(LABELS.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{p.name}: JSON 解析失败 {e}")
            continue
        shapes = d.get("shapes") or []
        if not shapes:
            empty += 1
        boxes: dict[str, list] = {}
        for s in shapes:
            name = s.get("label")
            if name not in schema:
                errors.append(f"{p.name}: 未知类别 {name!r}")
                continue
            counts[name] += 1
            bb = bbox_of(s)
            if bb is None:
                errors.append(f"{p.name}/{name}: 点数不足")
                continue
            x1, y1, x2, y2 = bb
            if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
                errors.append(f"{p.name}/{name}: 坐标越界 ({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
            area = (x2 - x1) * (y2 - y1)
            areas.append(area)
            if area < MIN_AREA:
                errors.append(f"{p.name}/{name}: 面积过小 {area:.0f}px²")
            if schema[name]["type"] == "bbox":
                boxes.setdefault(name, []).append(bb)
        for name, bs in boxes.items():
            for i in range(len(bs)):
                for j in range(i + 1, len(bs)):
                    r = iou(bs[i], bs[j])
                    if r > 0.5:
                        errors.append(f"{p.name}/{name}: 同类框重叠 IoU={r:.2f}")

    print(f"空标注 {empty} 个")
    print("类别分布:", dict(counts) or "无")
    if areas:
        import statistics
        print(f"框面积 中位 {statistics.median(areas):.0f}px²  最小 {min(areas):.0f}  最大 {max(areas):.0f}")
    if errors:
        print(f"\n问题 {len(errors)} 条:")
        for e in errors[:20]:
            print("  -", e)
        if len(errors) > 20:
            print(f"  ... 其余 {len(errors) - 20} 条")
    else:
        print("\n无问题")
    if a.strict and errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
