"""离线开环评测：模型预测 vs 视频真值标签 + 真实推理延迟。

回答三个问题：
    1. 偏差有多大：逐动作 precision/recall/F1、转向 3 类混淆、预测是不是"恒定输出"
    2. 延迟多少：seg 掩码 + 网络前向 各自 p50/p95（batch=1，与闭环一致）
    3. 什么时候开始错：逐秒错配曲线，定位"第一个弯就歪"的起点

为什么要按"训练时的窗口约定"喂数据：模型 args 里 offsets 是**帧序号**（MULTI_OFFSETS），
所以必须先复现它训练时看到的时间跨度，再额外跑一次 20Hz 抽帧版本，量化时间尺度错配的代价。

    python -m tools.eval_offline --build-mask          # 先建 480x270 掩码缓存（一次）
    python -m tools.eval_offline                       # 评全部模型×全部录像
    python -m tools.eval_offline --runs ref_3097 --models data/models/bc_x.pt
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from tools.train_bc import BCNet

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "data" / "demos"
CACHE = ROOT / "data" / "cache"
SEG = ROOT / "runs" / "segment" / "labeling" / "runs" / "seg_v2" / "weights" / "best.pt"
ACTIONS = ["accel", "nitro", "brake", "left", "right", "drift", "item"]
SIZE = (480, 270)
OFFSETS = [0, -1, -2, -4, -6, -9, -12, -16]     # 与 qqracing.bc.data.MULTI_OFFSETS 一致


def load_rows(run: Path) -> list[dict]:
    rows = [json.loads(l) for l in (run / "demo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    keep = [r for r in rows if r.get("rs", 0) > 0.8]
    return keep or rows


def frame_files(run: Path, rows: list[dict]) -> list[Path]:
    return [run / "frames" / r["f"] for r in rows]


def build_masks(run: Path) -> Path:
    """对比赛帧跑 seg_v2，存 480x270 的 0/1 掩码（uint8），供评测与后续训练复用。"""
    from ultralytics import YOLO

    rows = load_rows(run)
    out = CACHE / f"{run.name}_mask_{SIZE[0]}x{SIZE[1]}.npy"
    if out.exists():
        return out
    CACHE.mkdir(parents=True, exist_ok=True)
    seg = YOLO(str(SEG))
    arr = np.zeros((len(rows), SIZE[1], SIZE[0]), np.uint8)
    t0 = time.perf_counter()
    for i, r in enumerate(rows):
        img = cv2.imread(str(run / "frames" / r["f"]))
        if img is None:
            continue
        res = seg.predict(img, imgsz=640, conf=0.25, verbose=False, device=0)[0]
        if res.masks is not None and len(res.masks) > 0:
            mm = (res.masks.data.max(0).values.cpu().numpy() > 0.5).astype(np.uint8)
            arr[i] = cv2.resize(mm, SIZE, interpolation=cv2.INTER_NEAREST)
    np.save(out, arr)
    print(f"  掩码 {run.name}: {len(rows)} 帧, {(time.perf_counter()-t0)/max(1,len(rows))*1000:.1f}ms/帧 -> {out.name}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["ref_3097", "ref_3126", "ref_3365", "ref_3613"])
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--build-mask", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--json", default="data/reports/offline_eval.json")
    ap.add_argument("--stride", type=int, default=1, help="帧抽样步长（1=全部）")
    a = ap.parse_args()

    runs = [DEMOS / r for r in a.runs]
    if a.build_mask:
        for run in runs:
            build_masks(run)
        return

    models = a.models or [str(p) for p in sorted((ROOT / "data" / "models").glob("bc_*.pt"))]
    dev = a.device if torch.cuda.is_available() else "cpu"
    report: dict = {}

    for mp in models:
        ck = torch.load(mp, map_location="cpu", weights_only=False)
        args = ck.get("args", {})
        w, h = ck.get("size") or args.get("size") or SIZE
        offs = ck.get("offsets", OFFSETS)
        n_feat = ck.get("n_feat")
        if n_feat is None:
            n_feat = 4 if args.get("state") else 0
        in_ch = ck.get("in_ch") or (4 * len(offs) if args.get("mask") else 3 * len(offs))
        net = BCNet(in_ch=in_ch, n_out=len(ACTIONS), width=args.get("width", 64), n_feat=n_feat).to(dev)
        net.load_state_dict(ck["model"])
        net.eval()
        need = max(abs(o) for o in offs) + 1
        tag = Path(mp).stem
        report[tag] = {"size": [w, h], "offsets": list(offs), "n_feat": n_feat,
                       "grip": args.get("grip"), "trained_lr": args.get("lr"), "runs": {}}

        for run in runs:
            rows = load_rows(run)[::a.stride]
            maskf = CACHE / f"{run.name}_mask_{SIZE[0]}x{SIZE[1]}.npy"
            if not maskf.exists():
                build_masks(run)
            masks_all = np.load(maskf, mmap_mode="r")
            # 与 rows 对齐（rows 可能被 stride 抽过）：用文件名索引
            all_rows = [json.loads(l) for l in (run / "demo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            _race = [r for r in all_rows if r.get("rs", 0) > 0.8] or all_rows
            idx_of = {r["f"]: k for k, r in enumerate(_race)}
            ring_img: list[np.ndarray] = []
            ring_msk: list[np.ndarray] = []
            probs, labels, fwd_ms, times = [], [], [], []
            from qqracing.vision.road_state import road_state

            files = [run / "frames" / r["f"] for r in rows]
            per = 4 if in_ch == 4 * len(offs) else 3
            with torch.no_grad():
                for r, fp in zip(rows, files):
                    img = cv2.imread(str(fp))
                    if img is None:
                        img = np.zeros((h, w, 3), np.uint8)
                    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                    ring_img.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    mi = idx_of.get(r["f"], -1)
                    msk = np.asarray(masks_all[mi]) if mi >= 0 else np.zeros((h, w), np.uint8)
                    ring_msk.append(cv2.resize(msk, (w, h), interpolation=cv2.INTER_NEAREST))
                    if len(ring_img) > need:
                        ring_img.pop(0)
                        ring_msk.pop(0)
                    if len(ring_img) < need:
                        continue
                    base = len(ring_img) - 1
                    pick = [max(0, min(base, base + o)) for o in offs]
                    x = np.empty((h, w, per * len(pick)), np.uint8)
                    for k, pi in enumerate(pick):
                        if per == 4:
                            x[:, :, k * 4:k * 4 + 3] = ring_img[pi]
                            x[:, :, k * 4 + 3] = ring_msk[pi] * 255
                        else:
                            x[:, :, k * 3:k * 3 + 3] = ring_img[pi]
                    xt = torch.from_numpy(x).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)
                    ft = None
                    if n_feat == 4:
                        st = road_state(np.asarray(masks_all[mi]) * 255)
                        ft = torch.from_numpy(st[None, :]).float().to(dev)
                    t = time.perf_counter()
                    out = torch.sigmoid(net(xt, ft)).squeeze(0).cpu().numpy()
                    fwd_ms.append((time.perf_counter() - t) * 1000)
                    probs.append(out)
                    labels.append([r.get(k, 0) for k in ACTIONS])
                    times.append(r["t"])

            P = np.stack(probs)
            Y = np.stack(labels).astype(np.int8)
            pred = (P > 0.5).astype(np.int8)
            res: dict = {"frames": int(len(P)), "fwd_ms": {"p50": round(float(np.median(fwd_ms)), 2),
                                                           "p95": round(float(np.percentile(fwd_ms, 95)), 2)}}
            per_cls = {}
            for k, name in enumerate(ACTIONS):
                tp = int(((pred[:, k] == 1) & (Y[:, k] == 1)).sum())
                fp = int(((pred[:, k] == 1) & (Y[:, k] == 0)).sum())
                fn = int(((pred[:, k] == 0) & (Y[:, k] == 1)).sum())
                prec = tp / (tp + fp) if tp + fp else float("nan")
                rec = tp / (tp + fn) if tp + fn else float("nan")
                f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and prec + rec) else float("nan")
                per_cls[name] = {"label": round(float(Y[:, k].mean()), 3),
                                 "pred": round(float(pred[:, k].mean()), 3),
                                 "P": round(prec, 3), "R": round(rec, 3), "F1": round(f1, 3)}
            res["per_action"] = per_cls

            # 转向 3 类
            lab_s = np.where(Y[:, 3] > 0, 0, np.where(Y[:, 4] > 0, 2, 1))   # 0=左 1=直 2=右
            pr_s = np.where(P[:, 4] - P[:, 3] > 0.15, 2, np.where(P[:, 3] - P[:, 4] > 0.15, 0, 1))
            cm = np.zeros((3, 3), int)
            for t_, p_ in zip(lab_s, pr_s):
                cm[t_, p_] += 1
            res["steer_confusion"] = cm.tolist()
            res["steer_acc"] = round(float((lab_s == pr_s).mean()), 3)
            res["steer_sign_agree"] = round(float(((lab_s > 0) == (pr_s > 0)).mean()), 3)  # 左/非左
            # 平凡基线：永远"直行"的准确率。模型必须显著超过它才算学到东西。
            res["steer_base_straight"] = round(float((lab_s == 1).mean()), 3)
            res["steer_delta_vs_base"] = round(res["steer_acc"] - res["steer_base_straight"], 3)

            # 时序：预测与标签的互相关（正滞后 = 预测落后）
            lr = Y[:, 4] - Y[:, 3]
            pp = P[:, 4] - P[:, 3]
            best_lag, best_c = 0, -2.0
            for lag in range(-15, 16):
                if lag > 0:
                    c = float(np.corrcoef(pp[:-lag], lr[lag:])[0, 1])
                elif lag < 0:
                    c = float(np.corrcoef(pp[-lag:], lr[:lag])[0, 1])
                else:
                    c = float(np.corrcoef(pp, lr)[0, 1])
                if c == c and c > best_c:
                    best_c, best_lag = c, lag
            res["steer_lag_frames"] = best_lag
            res["steer_lag_ms_at60"] = round(best_lag / 60 * 1000)
            res["steer_corr_at0"] = round(float(np.corrcoef(pp, lr)[0, 1]), 3)

            # 逐秒错配（转向）：找"开始歪"的位置
            tarr = np.array(times[:len(lab_s)])
            wrong = (lab_s != pr_s).astype(float)
            secs = np.floor(tarr).astype(int)
            curve = {}
            for s_ in np.unique(secs):
                curve[int(s_)] = round(float(wrong[secs == s_].mean()), 3)
            res["steer_err_per_sec"] = curve
            first_bad = next((s for s in sorted(curve) if curve[s] >= 0.6), None)
            res["first_bad_sec"] = first_bad
            report[tag]["runs"][run.name] = res
            res["per_frame_ms"] = round(float(np.median(fwd_ms)), 2)
            print(f"{tag} {run.name}: 帧 {res['frames']} 转向acc {res['steer_acc']} "
                  f"(基线 {res['steer_base_straight']}, Δ {res['steer_delta_vs_base']:+}) "
                  f"相关 {res['steer_corr_at0']} 滞后 {res['steer_lag_frames']}帧 "
                  f"首个崩点 {first_bad}s 前向p50 {res['fwd_ms']['p50']}ms")

    out = ROOT / a.json
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告 -> {out}")


if __name__ == "__main__":
    main()
