"""统计标注进度：每类多少个实例、多少张图已标注。

    python -m tools.label_stats
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "labeling" / "dataset" / "labels"
CLASSES = [l.strip() for l in (ROOT / "labeling" / "classes.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
# 预标四类：只统计"人工加过"的类别要看它们之外
PREL = {"speed_hud", "map_panel", "nitro_hud", "car_self"}


def main() -> None:
    files = sorted(LABELS.glob("*.json"))
    per_class: Counter = Counter()
    per_class_files: Counter = Counter()
    empty = 0
    big_shapes = 0
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        shapes = d.get("shapes") or []
        if not shapes:
            empty += 1
        seen = set()
        for s in shapes:
            lab = s.get("label", "?")
            per_class[lab] += 1
            if lab not in seen:
                per_class_files[lab] += 1
                seen.add(lab)
            if s.get("shape_type") == "polygon":
                big_shapes += 1

    print(f"图片 {len(files)} 张 | 空标注 {empty} 张 | 多边形 {big_shapes} 个\n")
    print(f"{'类别':<12}{'实例数':>8}{'出现图数':>10}")
    for c in CLASSES:
        print(f"{c:<12}{per_class.get(c, 0):>8}{per_class_files.get(c, 0):>10}")
    extra = [c for c in per_class if c not in CLASSES]
    if extra:
        print("\n⚠️ 不在 classes.txt 里的标签（训练会被忽略）:", extra)

    done = per_class_files.get("road", 0)
    print(f"\nroad 已标 {done}/{len(files)} 张（第一版目标 300 张，当前批次 76 张）")
    need = {"road": 300, "curb": 200, "wall": 200}
    for k, v in need.items():
        print(f"  {k}: {per_class_files.get(k, 0)}/{v}")


if __name__ == "__main__":
    main()
