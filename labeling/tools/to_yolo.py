"""X-AnyLabeling 标注 -> YOLO 数据集（det + seg 两套），并划分 train/val。

    python -m labeling.tools.to_yolo
    python -m labeling.tools.to_yolo --val 0.2 --skip-unlabeled

产出：
  exports/det/{images,labels}/{train,val} + data.yaml
  exports/seg/{images,labels}/{train,val} + data.yaml
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
IMAGES = HERE / "dataset" / "images"
LABELS = HERE / "dataset" / "labels"
EXPORTS = HERE / "exports"
SCHEMA = HERE / "schema.yaml"


def load_classes() -> list[dict]:
    return yaml.safe_load(SCHEMA.read_text(encoding="utf-8"))["classes"]


def norm_bbox(pts: list[list[float]], w: int, h: int) -> tuple[float, float, float, float] | None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    return (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, bw / w, bh / h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=float, default=0.15, help="验证集比例")
    ap.add_argument("--skip-unlabeled", action="store_true", help="没有 json 的图直接跳过")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    classes = load_classes()
    name_to_id = {c["name"]: c["id"] for c in classes}
    det_cls = [c for c in classes if c["type"] == "bbox"]
    seg_cls = [c for c in classes if c["type"] == "polygon"]

    imgs = sorted(list(IMAGES.glob("*.jpg")) + list(IMAGES.glob("*.png")))
    if not imgs:
        raise SystemExit("dataset/images 为空")

    pairs: list[tuple[Path, Path | None]] = []
    for img in imgs:
        js = LABELS / f"{img.stem}.json"
        if js.exists():
            pairs.append((img, js))
        elif not a.skip_unlabeled:
            pairs.append((img, None))

    random.Random(a.seed).shuffle(pairs)
    n_val = max(1, int(len(pairs) * a.val)) if a.val > 0 else 0
    splits = {"val": pairs[:n_val], "train": pairs[n_val:]}

    for kind in ("det", "seg"):
        cls_list = det_cls if kind == "det" else seg_cls
        remap = {c["id"]: i for i, c in enumerate(cls_list)}   # YOLO 要求 0..N-1 连续
        root = EXPORTS / kind
        if root.exists():
            shutil.rmtree(root)
        for sp, items in splits.items():
            (root / "images" / sp).mkdir(parents=True, exist_ok=True)
            (root / "labels" / sp).mkdir(parents=True, exist_ok=True)
            for img, js in items:
                shutil.copy2(img, root / "images" / sp / img.name)
                txt = root / "labels" / sp / f"{img.stem}.txt"
                lines: list[str] = []
                if js is not None:
                    d = json.loads(js.read_text(encoding="utf-8"))
                    h, w = 800, 1280
                    for s in d.get("shapes") or []:
                        name = s.get("label")
                        if name not in name_to_id:
                            continue
                        cid = name_to_id[name]
                        if cid not in remap:
                            continue
                        cid = remap[cid]
                        pts = s.get("points") or []
                        if kind == "det" and s.get("shape_type") == "rectangle":
                            bb = norm_bbox(pts, w, h)
                            if bb:
                                lines.append(f"{cid} {bb[0]:.6f} {bb[1]:.6f} {bb[2]:.6f} {bb[3]:.6f}")
                        elif kind == "seg" and s.get("shape_type") == "polygon" and len(pts) >= 3:
                            coords = " ".join(f"{p[0] / w:.6f} {p[1] / h:.6f}" for p in pts)
                            lines.append(f"{cid} {coords}")
                if lines:
                    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
                else:
                    txt.write_text("", encoding="utf-8")   # 负样本保留空文件

        yml = {
            "path": str(root).replace("\\", "/"),
            "train": "images/train",
            "val": "images/val",
            "names": {i: c["name"] for i, c in enumerate(cls_list)},
        }
        (root / "data.yaml").write_text(yaml.safe_dump(yml, allow_unicode=True, sort_keys=False), encoding="utf-8")
        n_txt = len(list((root / "labels" / "train").glob("*.txt")))
        n_nonempty = sum(1 for p in (root / "labels" / "train").glob("*.txt") if p.stat().st_size > 0)
        print(f"{kind}: train {n_txt} (含标签 {n_nonempty}) | val {len(list((root / 'labels' / 'val').glob('*.txt')))} -> {root}")

    print(f"\n类别映射 det={ {i: c['name'] for i, c in enumerate(det_cls)} }")
    print(f"类别映射 seg={ {i: c['name'] for i, c in enumerate(seg_cls)} }")


if __name__ == "__main__":
    main()
