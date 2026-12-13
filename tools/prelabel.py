"""生成 X-AnyLabeling 预标注文件（人只需要修正，不用从零画）。

当前预标四类固定位置目标（1280×800 原生化）：
    speed_hud   右下速度表数字区域
    map_panel   右侧「道路前方地图」面板
    nitro_hud   底部氮气条
    car_self    自车大致范围（需要人微调）

用法：
    python -m tools.prelabel --images labeling/dataset/images --labels labeling/dataset/labels
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (label, shape_type, points) —— 绝对像素，1280x800
PRE = [
    ("speed_hud", "rectangle", [(1096, 694), (1204, 752)]),
    ("map_panel", "rectangle", [(1006, 200), (1282, 470)]),
    ("nitro_hud", "rectangle", [(470, 690), (812, 716)]),
    ("car_self", "rectangle", [(500, 470), (790, 640)]),
]

XL_VERSION = "2.4.0"


def make_json(image_path: Path, w: int, h: int, label_dir: Path | None = None) -> dict:
    shapes = []
    for label, stype, pts in PRE:
        # 按实际分辨率缩放
        sx, sy = w / 1280.0, h / 800.0
        shapes.append({
            "label": label,
            "points": [[round(x * sx, 1), round(y * sy, 1)] for x, y in pts],
            "group_id": None,
            "shape_type": stype,
            "flags": {},
        })
    # imagePath 必须是「相对标签文件」的路径，否则 X-AnyLabeling 读不到图
    rel = image_path.name
    if label_dir is not None:
        rel = os.path.relpath(image_path, label_dir).replace("\\", "/")
    return {"version": XL_VERSION, "flags": {}, "shapes": shapes,
            "imagePath": rel, "imageData": None, "imageHeight": h, "imageWidth": w}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="labeling/dataset/images")
    ap.add_argument("--labels", default="labeling/dataset/labels")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已有 json（默认跳过）")
    a = ap.parse_args()

    import cv2

    img_dir = ROOT / a.images
    lbl_dir = ROOT / a.labels
    lbl_dir.mkdir(parents=True, exist_ok=True)
    n_new = n_skip = 0
    for p in sorted(img_dir.glob("*.jpg")):
        out = lbl_dir / f"{p.stem}.json"
        if out.exists() and not a.overwrite:
            n_skip += 1
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        out.write_text(json.dumps(make_json(p, w, h, lbl_dir), ensure_ascii=False, indent=1), encoding="utf-8")
        n_new += 1
    print(f"预标 {n_new} 张，跳过 {n_skip} 张 -> {lbl_dir}")


if __name__ == "__main__":
    main()
