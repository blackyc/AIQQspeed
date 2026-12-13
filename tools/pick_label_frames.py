"""从人工演示里挑"有特点"的关键帧，供标注（替代一堆重复帧）。

选帧三个条件：
  1. 转向强度：|left-right| 的滑动均值高 -> 弯道
  2. 视觉多样性：与已选帧的灰度差要够大 -> 不重复
  3. 时间间隔：两次选取至少隔 1.2s -> 不扎堆

    python -m tools.pick_label_frames --n 36 --out labeling/dataset/curated
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "data" / "demos"


def sig(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, (32, 18), interpolation=cv2.INTER_AREA)
    v = im.astype(np.float32) / 255.0
    return v - v.mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="demo5_021640,demo6_021814,demo7_021945")
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--min-gap", type=float, default=1.2)
    ap.add_argument("--min-dist", type=float, default=0.055)
    ap.add_argument("--out", default=str(ROOT / "labeling" / "dataset" / "curated"))
    a = ap.parse_args()

    rows = []
    for name in a.demos.split(","):
        d = DEMOS / name.strip()
        js = d / "demo.jsonl"
        if not js.exists():
            continue
        for line in js.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("rs", 0) <= 0.8:
                continue
            r["demo"] = d.name
            r["path"] = d / "frames" / r["f"]
            rows.append(r)
    if not rows:
        raise SystemExit("没有比赛帧")

    # 转向强度：用 7 帧滑窗的 |left-right| 均值 + 漂移加权
    steer = np.array([(r.get("left", 0) - r.get("right", 0)) for r in rows], float)
    drift = np.array([r.get("drift", 0) for r in rows], float)
    k = np.ones(7) / 7
    curv = np.abs(np.convolve(steer, k, mode="same")) + 0.35 * np.convolve(drift, k, mode="same")

    cand = sorted(range(len(rows)), key=lambda i: -curv[i])
    picked: list[int] = []
    sigs: list[np.ndarray] = []
    for i in cand:
        if len(picked) >= a.n:
            break
        if any(abs(rows[i]["t"] - rows[j]["t"]) < a.min_gap and rows[i]["demo"] == rows[j]["demo"]
               for j in picked):
            continue
        s = sig(rows[i]["path"])
        if sigs and min(float(np.abs(s - t).mean()) for t in sigs) < a.min_dist:
            continue
        picked.append(i)
        sigs.append(s)

    picked.sort(key=lambda i: (rows[i]["demo"], rows[i]["t"]))
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    manifest, cells = [], []
    for n, i in enumerate(picked, 1):
        r = rows[i]
        tag = "curve" if curv[i] > 0.35 else "straight"
        dst = out / f"road_{n:03d}_{r['demo'][:5]}_t{r['t']:05.1f}_{tag}.jpg"
        shutil.copy2(r["path"], dst)
        manifest.append({"file": dst.name, "demo": r["demo"], "t": r["t"],
                         "curve": round(float(curv[i]), 3), "tag": tag,
                         "keys": {k2: r.get(k2, 0) for k2 in ("accel", "left", "right", "drift", "item")}})
        if len(cells) < 36:
            im = cv2.imread(str(dst))
            im = cv2.resize(im, (320, 200))
            cv2.putText(im, f"{n:02d} t{r['t']:.0f}s {tag}", (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cells.append(im)

    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    while len(cells) % 6:
        cells.append(np.zeros_like(cells[0]))
    rows_img = [np.hstack(cells[i:i + 6]) for i in range(0, len(cells), 6)]
    cv2.imwrite(str(ROOT / "data" / "frames" / "curated_preview.jpg"), np.vstack(rows_img))

    nc = sum(1 for m in manifest if m["tag"] == "curve")
    print(f"选中 {len(manifest)} 张（弯道 {nc} / 直道 {len(manifest) - nc}）-> {out}")
    print("预览 data/frames/curated_preview.jpg")


if __name__ == "__main__":
    main()
