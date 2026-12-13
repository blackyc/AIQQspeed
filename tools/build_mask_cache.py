"""为每段演示预计算"路面掩码"，供 BC 模型当额外输入通道。

掩码由 seg_v2 模型生成（mAP50 0.965），缓存为 uint8 的 .npy，与 load_demo(only_race=True)
的行序严格对齐，这样 Dataset 里直接按行号取即可。

    python -m tools.build_mask_cache --size 480x270
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from qqracing.bc.data import DEMOS, load_demo

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
SEG_W = ROOT / "runs" / "segment" / "labeling" / "runs" / "seg_v2" / "weights" / "best.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="480x270")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--demos", default=None, help="逗号分隔，默认全部")
    a = ap.parse_args()
    w, h = (int(x) for x in a.size.lower().split("x"))

    from ultralytics import YOLO

    model = YOLO(str(SEG_W))
    CACHE.mkdir(parents=True, exist_ok=True)

    names = a.demos.split(",") if a.demos else [d.name for d in sorted(DEMOS.glob("demo*")) if d.is_dir()]
    for name in names:
        demo = DEMOS / name.strip()
        rows = load_demo(demo, only_race=True)
        if not rows:
            continue
        out = CACHE / f"{demo.name}_mask_{w}x{h}.npy"
        if out.exists():
            print(f"跳过（已存在）{out.name}")
            continue
        paths = [str(r["path"]) for r in rows]
        masks = np.zeros((len(paths), h, w), np.uint8)
        t0 = time.time()
        B = 16
        for i in range(0, len(paths), B):
            res = model.predict(paths[i:i + B], imgsz=640, conf=a.conf, verbose=False, device=0)
            for j, r in enumerate(res):
                if r.masks is None or len(r.masks) == 0:
                    continue
                m = (r.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8)
                masks[i + j] = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        np.save(out, masks)
        print(f"{demo.name}: {len(paths)} 帧 -> {out.name} | 命中率 {masks.mean(axis=(1,2)).astype(bool).mean():.0%} | {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
