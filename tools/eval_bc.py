"""离线评估 BC 策略：按 20Hz 重放演示，把模型输出和人工按键逐帧比对。

目的：上机前先确认"在关键路段模型到底按了什么"，避免无效实跑。
用训练时缓存的 RGB + 掩码，行为和线上完全一致（同样是 8 个时间点偏移）。

    python -m tools.eval_bc --model data/models/bc_20261214_015622.pt --demo demo5_021640
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from qqracing.bc.data import ACTIONS, ACTION_KEYS, CACHE, DEMOS, MULTI_OFFSETS, load_demo
from tools.train_bc import BCNet

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--demo", default="demo5_021640")
    ap.add_argument("--size", default=None)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--window", type=float, default=6.0, help="关键路段前后多少秒展示明细")
    a = ap.parse_args()

    ck = torch.load(a.model, map_location="cpu")
    args = ck["args"]
    w, h = args.get("size", [480, 270]) if not a.size else (int(x) for x in a.size.split("x"))
    offsets = args.get("offsets") or list(range(-(args["window"] - 1), 1))
    in_ch = args.get("in_ch", 3 * len(offsets))
    use_mask = in_ch == 4 * len(offsets)

    n_feat = args.get("n_feat", 0)
    net = BCNet(in_ch=in_ch, n_out=len(ACTIONS), width=args["width"], n_feat=n_feat)
    net.load_state_dict(ck["model"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(dev).eval()

    rgb = np.load(CACHE / f"{a.demo}_{w}x{h}.npy", mmap_mode="r")
    mask = None
    if use_mask:
        mp = CACHE / f"{a.demo}_mask_{w}x{h}.npy"
        if mp.exists():
            mask = np.load(mp, mmap_mode="r")
        else:
            raise SystemExit(f"缺掩码缓存: {mp}")

    rows = load_demo(DEMOS / a.demo, only_race=True)
    need = max(abs(o) for o in offsets)
    if len(rows) != len(rgb):
        raise SystemExit(f"行数不一致: rows={len(rows)} rgb={len(rgb)}")

    # 速度标量（与训练一致：相邻帧灰度差 /20）
    speed = None
    try:
        g = np.asarray(rgb[..., 0], dtype=np.int16)
        d1 = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))
        speed = np.concatenate([[d1[0]], d1]).astype(np.float32) / 20.0
    except Exception:  # noqa: BLE001
        speed = None

    preds, gts, ts = [], [], []
    with torch.no_grad():
        for i in range(need, len(rows)):
            idxs = [i + o for o in offsets]
            if mask is not None:
                x = np.empty((h, w, 4 * len(idxs)), np.uint8)
                for k, j in enumerate(idxs):
                    x[:, :, k * 4:k * 4 + 3] = rgb[j]
                    x[:, :, k * 4 + 3] = mask[j] * 255
            else:
                x = np.concatenate([rgb[j] for j in idxs], axis=2)
            t = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float().div_(255.0)
            t = t.unsqueeze(0).to(dev)
            ft = None
            if n_feat:
                hist = []
                for kb in (3, 2, 1):
                    jj = max(0, i - kb)
                    hist.extend(rows[jj].get(k2, 0) for k2 in ACTIONS)
                spd = float(min(1.0, speed[i])) if speed is not None else 0.0
                ft = torch.tensor([hist + [spd]], dtype=torch.float32, device=dev)
            prob = torch.sigmoid(net(t, ft))[0].float().cpu().numpy()
            preds.append(prob)
            gts.append(np.array([rows[i].get(k, 0) for k in ACTIONS], float))
            ts.append(rows[i]["t"])

    preds = np.array(preds)
    gts = np.array(gts)
    ts = np.array(ts)
    pb = (preds >= a.thr).astype(int)

    print(f"\n样本 {len(ts)} 帧 | 输入 {in_ch} 通道 {'(含掩码)' if use_mask else ''}")
    print(f"{'动作':8}{'P':>7}{'R':>7}{'F1':>7}{'真人占空':>9}{'模型占空':>9}")
    for k, name in enumerate(ACTIONS):
        tp = int(((pb[:, k] == 1) & (gts[:, k] == 1)).sum())
        fp = int(((pb[:, k] == 1) & (gts[:, k] == 0)).sum())
        fn = int(((pb[:, k] == 0) & (gts[:, k] == 1)).sum())
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-6, p + r)
        print(f"{name:8}{p:7.2f}{r:7.2f}{f1:7.2f}{gts[:, k].mean():9.2f}{pb[:, k].mean():9.2f}")

    # 关键路段：真人第一次持续打方向的地方（通常就是第一个弯）
    turn = (gts[:, ACTIONS.index("left")] > 0) | (gts[:, ACTIONS.index("right")] > 0)
    first = int(np.argmax(np.convolve(turn, np.ones(5), mode="same") >= 4)) if turn.any() else 0
    t0 = ts[first]
    lo, hi = t0 - a.window, t0 + a.window
    sel = (ts >= lo) & (ts <= hi)
    print(f"\n第一个弯附近（t={t0:.1f}s，展示 {lo:.1f}~{hi:.1f}s）：")
    print(f"{'t':>7}  {'真人':22} {'模型(>0.5)':22} 一致")
    for i in np.nonzero(sel)[0][::5]:
        gt = [ACTIONS[k][:5] for k in range(len(ACTIONS)) if gts[i, k]]
        md = [ACTIONS[k][:5] for k in range(len(ACTIONS)) if pb[i, k]]
        print(f"{ts[i]:7.2f}  {'+'.join(gt) or '-':22} {'+'.join(md) or '-':22} {'✓' if gt == md else '✗'}")

    exact = float((pb == gts).all(axis=1).mean())
    print(f"\n逐帧完全一致率 {exact:.1%}")
    print(f"参考：全程时长 {ts[-1] - ts[0]:.1f}s")


if __name__ == "__main__":
    main()
