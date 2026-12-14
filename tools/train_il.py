"""IL 主训练：全量 / K-Fold / 增量微调 / 恢复训练 / 版本管理。

关键修正（都来自离线评测的证据）：
    1. 窗口按**毫秒**取最近帧（禁用帧序号 -> 修掉 250ms 滞后）
    2. 转向 = 连续回归（Huber），不再逐帧二分类
    3. 分轴池化（model.py），保住横向精度
    4. 风格分层：漂移段/抓地段各自加权，避免"永不漂"
    5. 不加 state 通道（实测该通道恒定输出"左"）

    python -m tools.train_il --prep                # 建 320x180 图像/掩码缓存
    python -m tools.train_il --folds              # 4 折交叉验证（每折 ~2 分钟）
    python -m tools.train_il --final --epochs 120  # 全量训一版上线用
    # 增量微调（加载最佳权重 -> 新数据+历史回放 -> 低 lr -> 早停 -> 门禁晋升）
    python -m tools.train_il --finetune --new-runs demo5_021640 demo6_021814 \
        --epochs 20 --lr 6e-5 --replay-ratio 0.25 --freeze-blocks 2 --patience 5
    # 恢复训练（完整恢复优化器/调度器/EMA/RNG，不是增量微调）
    python -m tools.train_il --resume data/models/run_xxx.pt --epochs 60
    # 发布/回滚/全量触发检查
    python -m tools.train_il --promote <version> --live-eval cand.json --live-base base.json
    python -m tools.train_il --rollback <version>
    python -m tools.train_il --full-trigger-check
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from qqracing.il.model import ILNet

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "data" / "demos"
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "data" / "models"
W, H = 320, 180

OFF_MS = [0, 33, 66, 132, 200, 300, 450, 600]      # 前视 0~600ms（按毫秒，不按帧）

# HUD 区域（320x180 坐标）：(y0, y1, x0, x1)。
# 左下角回放按键面板会把真实按键高亮直接画在画面上，是标签泄漏；
# 其余 HUD（小地图/计时/速度/N2O/回放条）也一并遮掉，避免模型学静态贴图。
HUD_BOXES = [
    (0, 48, 0, 72),        # 左上小地图
    (0, 44, 246, 320),     # 右上计时/圈数
    (110, 154, 0, 92),     # 左下按键面板（泄漏源）
    (150, 180, 0, 72),     # 左下回放控制条
    (154, 180, 88, 244),   # 底部 N2O 条
    (126, 180, 246, 320),  # 右下速度表
]

def mask_hud_(x):
    n_t = x.shape[0] // 4
    for y0, y1, x0, x1 in HUD_BOXES:
        for c in range(n_t):
            x[c * 4:c * 4 + 4, y0:y1, x0:x1] = 0
    return x


# ---------------- 缓存 ----------------
def prep(runs: list[str]) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in runs:
        run = DEMOS / name
        rows = [json.loads(l) for l in (run / "demo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        race = [r for r in rows if r.get("rs", 0) > 0.8] or rows
        ip = CACHE / f"{name}_img_{W}x{H}.npy"
        if not ip.exists():
            arr = np.zeros((len(race), H, W, 3), np.uint8)
            for i, r in enumerate(race):
                img = cv2.imread(str(run / "frames" / r["f"]))
                if img is None:
                    continue
                arr[i] = cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            np.save(ip, arr)
        mp = CACHE / f"{name}_mask_{W}x{H}.npy"
        if not mp.exists():
            src = CACHE / f"{name}_mask_480x270.npy"
            if src.exists():
                m = np.load(src, mmap_mode="r")
                arr = np.zeros((len(m), H, W), np.uint8)
                for i in range(len(m)):
                    arr[i] = cv2.resize(np.asarray(m[i]), (W, H), interpolation=cv2.INTER_NEAREST)
                np.save(mp, arr)
            else:
                np.save(mp, np.zeros((len(race), H, W), np.uint8))
        print(f"  {name}: {len(race)} 帧")


# ---------------- 数据集 ----------------
class SeqDS(Dataset):
    """一条样本 = 8 个时间点（毫秒）的 RGB+掩码 拼成 32 通道。

    时间抖动：每次取 ±1 帧抖动后再按毫秒找最近帧（模拟推理侧 60fps 相位差）。
    subset: {run: [race-frame index, ...]}，缺省用整段（保持旧行为）。
    """

    def __init__(self, runs: list[str], jitter: bool = False, stride: int = 1,
                 mask_hud: bool = True, subset: dict[str, list[int]] | None = None) -> None:
        self.items: list[tuple[str, int]] = []
        self.jitter = jitter
        self.mask_hud = mask_hud
        self.runs = runs
        self.meta: dict[str, dict] = {}
        for name in runs:
            rows = [json.loads(l) for l in (DEMOS / name / "demo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            race = [r for r in rows if r.get("rs", 0) > 0.8] or rows
            if subset is not None:
                idxs = [int(i) for i in subset.get(name, []) if 0 <= int(i) < len(race)]
            else:
                idxs = list(range(len(race)))
            self.items += [(name, i) for i in idxs]
            # 一次性把标签/时间抽成数组（早前版本每个样本重读 jsonl，慢 100 倍）
            self.meta[name] = {
                "t": np.array([r["t"] for r in race], float),
                "steer": np.array([float(r.get("right", 0)) - float(r.get("left", 0)) for r in race], np.float32),
                "amb": np.array([float(r.get("right", 0) > 0 and r.get("left", 0) > 0) for r in race], np.float32),
                "aux": np.array([[r.get("drift", 0), r.get("nitro", 0), r.get("accel", 0)] for r in race], np.float32),
            }
        self.items = self.items[::stride]
        self._cache: dict[str, tuple] = {}

    def _get(self, name: str):
        if name not in self._cache:
            self._cache[name] = (
                np.load(CACHE / f"{name}_img_{W}x{H}.npy", mmap_mode="r"),
                np.load(CACHE / f"{name}_mask_{W}x{H}.npy", mmap_mode="r"),
                self.meta[name]["t"],
            )
        return self._cache[name]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int):
        name, i = self.items[k]
        img, msk, t = self._get(name)
        j = 0
        if self.jitter:
            j = int(np.random.randint(-1, 2))
        i2 = min(max(i + j, 0), len(t) - 1)
        md = self.meta[name]
        ti = t[i2]
        idxs = [int(np.argmin(np.abs(t - (ti - m / 1000.0)))) for m in OFF_MS]
        idxs = [min(max(x, 0), len(t) - 1) for x in idxs]
        x = np.empty((len(idxs) * 4, H, W), np.uint8)
        for c, ix in enumerate(idxs):
            x[c * 4:c * 4 + 3] = np.transpose(img[ix], (2, 0, 1))
            x[c * 4 + 3] = msk[ix] * 255
        if self.mask_hud:
            mask_hud_(x)
        return (torch.from_numpy(x), torch.tensor(md["steer"][i2]),
                torch.tensor(md["amb"][i2]), torch.from_numpy(md["aux"][i2]), name)


# ---------------- 训练/评估 ----------------
def run_epoch(net, dl, opt, scaler, dev, train: bool = True, ema=None,
              steer_w: float = 5.0, pos_w=None) -> dict:
    net.train(train)
    tot, n = 0.0, 0
    preds, gts, aux_p, aux_g, names = [], [], [], [], []
    for x, steer, amb, aux, nm in dl:
        x = x.to(dev, non_blocking=True).float().div_(255.0)
        steer, amb, aux = steer.to(dev), amb.to(dev), aux.to(dev)
        with torch.set_grad_enabled(train):
            with torch.autocast("cuda", enabled=(dev == "cuda"), dtype=torch.float16):
                ps, pa = net(x)
                # 关键修正 1：转向帧加权。直行占 80%，不加权时 MAE 最优解是"永不转"。
                moving = (steer.abs() > 0.5).float()
                w = (1.0 - amb) * (1.0 + (steer_w - 1.0) * moving)
                l_steer = (F.huber_loss(ps, steer, reduction="none", delta=0.3) * w).sum() / w.sum().clamp_min(1)
                # 关键修正 2：漂移/小喷/油门都是稀有类，BCE 必须带 pos_weight，否则恒判 0
                l_aux = F.binary_cross_entropy_with_logits(pa, aux, pos_weight=pos_w)
                loss = l_steer + 0.5 * l_aux
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                if ema is not None:
                    ema.update(net)
        tot += float(loss.detach()) * len(x)
        n += len(x)
        preds.append(ps.detach().float().cpu())
        gts.append(steer.detach().float().cpu())
        aux_p.append(torch.sigmoid(pa.detach().float()).cpu())
        aux_g.append(aux.detach().float().cpu())
        names += list(nm)
    P, G = torch.cat(preds).numpy(), torch.cat(gts).numpy()
    AP, AG = torch.cat(aux_p).numpy(), torch.cat(aux_g).numpy()
    # 基线："永远不转"（steer=0）的 MAE；以及"只在真值为 0 时判对"的虚假准确率陷阱
    mae = float(np.mean(np.abs(P - G)))
    base = float(np.mean(np.abs(G)))
    mov = np.abs(G) > 0.5
    m = {"loss": tot / max(1, n), "steer_mae": mae,
         "mae_baseline_zero": base, "mae_gain": round(base - mae, 4),
         "dir_acc_all": float(np.mean(np.sign(np.round(P * 2) / 2) == np.sign(G))),
         "dir_acc_moving": float(np.mean(np.sign(P[mov]) == np.sign(G[mov]))) if mov.any() else float("nan"),
         "moving_ratio": float(mov.mean())}
    for i, k in enumerate(["drift", "boost", "accel"]):
        pr = (AP[:, i] > 0.5).astype(np.int8)
        gt = (AG[:, i] > 0.5).astype(np.int8)
        tp = int(((pr == 1) & (gt == 1)).sum()); fp = int(((pr == 1) & (gt == 0)).sum()); fn = int(((pr == 0) & (gt == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        m[f"{k}_f1"] = float(2 * prec * rec / (prec + rec)) if (prec == prec and rec == rec and prec + rec) else float("nan")
        m[f"{k}_pred"] = float(pr.mean()); m[f"{k}_gt"] = float(gt.mean())
    # 滞后：预测与真值的互相关峰（正=预测晚）
    best, bl = -2, 0
    for lag in range(-10, 11):
        a = P[:-lag] if lag > 0 else P
        b = G[lag:] if lag > 0 else (G if lag == 0 else G[-lag:])
        a = a[:len(b)]
        if len(a) > 30 and a.std() > 1e-6 and b.std() > 1e-6:
            c = float(np.corrcoef(a, b)[0, 1])
            if c > best:
                best, bl = c, lag
    m["steer_pred_std"] = round(float(np.std(P)), 4)
    m["drift_pred_mean"] = round(float(np.mean(AP[:, 0])), 3) if len(AP) else None
    m["lag_frames"] = bl
    m["corr"] = round(best, 3)
    return m


class EMA:
    def __init__(self, net, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in net.state_dict().items()}

    def update(self, net) -> None:
        for k, v in net.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    def copy_to(self, net) -> None:
        net.load_state_dict(self.shadow)


# ---------------- 工程辅助 ----------------
def _clean_for_json(o):
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {str(k): _clean_for_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_for_json(v) for v in o]
    if isinstance(o, np.generic):
        return _clean_for_json(o.item())
    return o

def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean_for_json(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def _seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def _snapshot(net) -> dict:
    return {k: v.detach().clone() for k, v in net.state_dict().items()}

def _pos_weight(ds: SeqDS, dev: str) -> torch.Tensor:
    parts = [ds.meta[r]["aux"] for r in ds.runs if len(ds.meta[r]["aux"])]
    if not parts:
        return torch.ones(3, dtype=torch.float32, device=dev)
    duty = np.concatenate(parts).mean(0).clip(0.01, 0.99)
    return torch.tensor((1 - duty) / duty, dtype=torch.float32, device=dev).clamp(1.0, 20.0)

def _model_signature() -> str:
    import hashlib
    raw = json.dumps({"cls": "ILNet", "in_ch": 32, "width": 48, "n_aux": 3, "off_ms": OFF_MS, "size": [W, H]}, sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:12]

def _load_il_checkpoint(path: Path, dev: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") != "il":
        raise ValueError(f"not an IL checkpoint: {path}")
    net = ILNet().to(dev)
    net.load_state_dict(ck["model"])
    return net, ck

def _score(va: dict) -> float:
    df1 = va.get("drift_f1")
    df1 = 0.0 if (df1 is None or not math.isfinite(float(df1))) else float(df1)
    score = float(va["steer_mae"]) - 0.02 * df1
    if not ((va.get("steer_pred_std") or 0) > 0.05):
        score = 1e9
    return score

def _checkpoint(net, args, hold: str, ep: int, mode: str, extra: dict | None = None) -> dict:
    ck = {"model": _snapshot(net), "kind": "il", "size": [W, H], "off_ms": OFF_MS,
          "in_ch": 4 * len(OFF_MS), "hold": hold, "mask_hud": not args.no_mask_hud,
          "best_ep": ep, "mode": mode, "lr": args.lr}
    if extra:
        ck.update(extra)
    return ck

def _freeze_blocks(net, n_blocks: int) -> int:
    frozen = 0
    if n_blocks <= 0:
        return 0
    # features 是 4 个 Sequential，每个含 Conv2d+BN+ReLU
    for i, blk in enumerate(net.features):
        if i >= n_blocks:
            break
        for p in blk.parameters():
            p.requires_grad = False
            frozen += 1
    return frozen

def _freeze_trunk(net) -> None:
    for p in getattr(net, "features", []).parameters():
        p.requires_grad = False

def _make_loader(ds: SeqDS, bs: int, workers: int, shuffle: bool, drop_last: bool = False):
    # Windows 多进程 DataLoader + pin_memory 会触发共享事件崩溃
    # (RuntimeError: Pin memory thread exited unexpectedly / Couldn't open shared event)，
    # 因此 Windows 下 workers>0 时关闭 pin_memory，单进程或非 Windows 保留。
    import os
    pin = torch.cuda.is_available() and (workers == 0 or os.name != "nt")
    kw = dict(num_workers=workers, pin_memory=pin,
              persistent_workers=workers > 0, prefetch_factor=4 if workers else None)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, drop_last=drop_last, **kw)

def _load_live(path: str | None):
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def _save_report(report: dict) -> Path:
    rp = ROOT / "data" / "reports" / f"train_il_{time.strftime('%Y%m%d_%H%M%S')}.json"
    _write_json(rp, report)
    return rp


# ---------------- 训练循环 ----------------
def _train_loop(net, ds_tr: SeqDS, ds_va: SeqDS, args, dev: str, mode: str,
                start_epoch: int = 1, resume_state: dict | None = None) -> dict:
    dl_tr = _make_loader(ds_tr, args.bs, args.workers, shuffle=True, drop_last=True)
    dl_va = _make_loader(ds_va, args.bs, args.workers, shuffle=False)
    pos_w = _pos_weight(ds_tr, dev)
    print(f"  aux 占空比 -> pos_weight {np.round(pos_w.cpu().numpy(), 2).tolist()}")
    params = [p for p in net.parameters() if p.requires_grad]
    lr = args.lr
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    total_epochs = start_epoch - 1 + args.epochs if resume_state else args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    ema = EMA(net, decay=0.99)
    ema_on = False
    if resume_state:
        try:
            opt.load_state_dict(resume_state["optimizer"])
            sched.load_state_dict(resume_state["scheduler"])
            if resume_state.get("scaler") and dev == "cuda":
                scaler.load_state_dict(resume_state["scaler"])
            if resume_state.get("ema"):
                ema.shadow = {k: v.detach().clone() for k, v in resume_state["ema"].items()}
            ema_on = bool(resume_state.get("ema_on", False))
            if resume_state.get("rng"):
                try:
                    torch.set_rng_state(resume_state["rng"]["torch"])
                    if torch.cuda.is_available() and resume_state["rng"].get("cuda"):
                        torch.cuda.set_rng_state_all(resume_state["rng"]["cuda"])
                    random.setstate(resume_state["rng"]["random"])
                    np.random.set_state(resume_state["rng"]["numpy"])
                except Exception as exc:
                    print(f"  [resume] RNG 状态恢复失败: {exc}")
            print(f"  [resume] 已恢复优化器/调度器/EMA，lr={opt.param_groups[0]['lr']:.2e}")
        except Exception as exc:
            print(f"  [resume] 部分状态恢复失败，继续: {exc}")
    best, best_ep, best_va, best_loss = 1e9, start_epoch - 1, None, float("inf")
    best_state = None
    bad_epochs = 0
    history = []
    stop_reason = "epochs_exhausted"
    t0 = time.time()
    for ep in range(start_epoch, start_epoch + args.epochs):
        if ep >= 3:
            ema_on = True if not resume_state else (ema_on or True)
        tr = run_epoch(net, dl_tr, opt, scaler, dev, True, (ema if ema_on else None),
                       steer_w=args.steer_w, pos_w=pos_w)
        sched.step()
        eval_now = (ep % max(1, args.val_every) == 0) or ep == start_epoch + args.epochs - 1 or args.val_every <= 1
        if eval_now:
            raw = _snapshot(net)
            if ema_on:
                ema.copy_to(net)
            va = run_epoch(net, dl_va, None, scaler, dev, False, pos_w=pos_w)
            if not (va.get("steer_pred_std") or 0) > 0.02:
                print(f"  [警告] ep{ep} 预测几乎是常数（std={va.get('steer_pred_std')}）")
            net.load_state_dict(raw)
            score = _score(va)
            history.append({"ep": ep, "train_loss": tr["loss"], "train_mae": tr["steer_mae"],
                            "val": {k: v for k, v in va.items() if k in (
                                "steer_mae", "mae_baseline_zero", "dir_acc_moving", "lag_frames",
                                "drift_f1", "steer_pred_std", "corr")}, "score": score})
            improved = score < best - 1e-9
            if improved:
                best, best_ep, best_va, best_loss = score, ep, va, tr["loss"]
                ema.copy_to(net) if ema_on else None
                best_state = _snapshot(net)
                if ema_on:
                    net.load_state_dict(raw)
                bad_epochs = 0
            else:
                bad_epochs += 1
            print(f"  ep{ep:3d} loss {tr['loss']:.4f} tr_mae {tr['steer_mae']:.3f} | "
                  f"val mae {va['steer_mae']:.3f}(0基线 {va['mae_baseline_zero']:.3f}) "
                  f"dir_mov {va['dir_acc_moving']:.3f} lag {va['lag_frames']} "
                  f"driftF1 {va['drift_f1']:.2f} score {score:.4f} bad {bad_epochs} {time.time()-t0:.0f}s")
            if args.early_stop and bad_epochs >= args.patience:
                stop_reason = f"early_stop(patience={args.patience})"
                print(f"  -> 早停 @ ep{ep}（{stop_reason}）")
                break
    # 收尾：恢复最佳权重（评估集上选出的 EMA 影子）
    if best_state is not None:
        net.load_state_dict(best_state)
    last_va = history[-1]["val"] if history else {}
    return {"best_score": best, "best_ep": best_ep, "last_ep": ep, "best_va": best_va or last_va,
            "best_loss": best_loss, "train": tr, "history": history, "stop_reason": stop_reason,
            "ema": {k: v.detach().clone() for k, v in ema.shadow.items()}, "ema_on": ema_on,
            "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict() if dev == "cuda" else None}


# ---------------- 完整 K-Fold / Final（保留旧行为） ----------------
def run_folds_and_final(args, report: dict) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.folds:
        jobs = [(r, [x for x in args.runs if x != r]) for r in args.runs]
    if args.final:
        jobs.append(("ALL", args.runs))
    for hold, train_runs in jobs:
        print(f"\n=== hold={hold} | train={train_runs} ===")
        ds_tr = SeqDS(train_runs, jitter=True, mask_hud=not args.no_mask_hud)
        ds_va = SeqDS([hold] if hold != "ALL" else train_runs, mask_hud=not args.no_mask_hud)
        net = ILNet().to(dev)
        res = _train_loop(net, ds_tr, ds_va, args, dev, "fold" if hold != "ALL" else "full")
        va = res["best_va"]; tr = res["train"]
        report["folds"][hold] = {"best_ep": res["best_ep"], "val": va, "train": tr,
                                 "stop_reason": res["stop_reason"]}
        print(f"  -> best ep{res['best_ep']}: mae {va['steer_mae']:.3f} vs 0基线 {va['mae_baseline_zero']:.3f}"
              f" (增益 {va['mae_gain']:+.4f}) dir_mov {va['dir_acc_moving']:.3f} lag {va['lag_frames']}")
        if hold != "ALL":
            torch.save(_checkpoint(net, args, hold, res["best_ep"], "fold"), OUT / f"il_{hold}.pt")
        else:
            # ALL：只在显式 --final 时训练，不参与逐次增量；保存为候选版本，不自动覆盖 best
            ck = _checkpoint(net, args, "ALL", res["best_ep"], "full",
                             {"data_runs": list(train_runs), "data_stats": _data_stats(ds_tr)})
            torch.save(ck, OUT / "il_ALL.pt")
            try:
                from qqracing.il.incremental import register_version
                from qqracing.il.incremental import promote_version
                vid, vp, reg2 = register_version(ck, {"mode": "full", "runs": list(train_runs),
                                                   "metrics": va, "benchmark": "train_all", "data_stats": _data_stats(ds_tr),
                                                   "model_signature": _model_signature()})
                report.setdefault("versions", []).append({"version": vid, "path": str(vp), "mode": "full"})
                if not reg2.get("best_version"):
                    promote_version(vid)
                    print(f"  [version] 首次全量训练，已-promote {vid} -> il_best.pt")
                else:
                    print(f"  [version] 全量候选已保存 -> {vid}（需 --promote 通过门禁才替换最佳）")
            except Exception as exc:
                print(f"  [version] 注册失败: {exc}")


def _metrics_on_same_bench(cand_e: dict, base_e: dict | None):
    """返回 (cand_metrics, base_metrics, bench_key)；bench_key='benchmark_mismatch' 表示两版本无共同基准。"""
    cm = dict(cand_e.get("metrics") or {})
    if not base_e:
        return cm, None, cand_e.get("benchmark")
    bm = dict(base_e.get("metrics") or {})
    cb, bb = cand_e.get("benchmark"), base_e.get("benchmark")
    if cb == bb and cb is not None:
        return cm, bm, cb
    c_map = dict(cand_e.get("metrics_by_bench") or {})
    b_map = dict(base_e.get("metrics_by_bench") or {})
    if cb:
        c_map.setdefault(cb, cm)
    if bb:
        b_map.setdefault(bb, bm)
    shared = [k for k in (bb, cb) if k and k in c_map and k in b_map]
    shared += [k for k in c_map if k in b_map and k not in shared]
    if shared:
        k = shared[0]
        return c_map[k], b_map[k], k
    return cm, None, "benchmark_mismatch"


def _data_stats(ds: SeqDS) -> dict:
    aux_parts = [ds.meta[r]["aux"] for r in ds.runs if len(ds.meta[r]["aux"])]
    if not aux_parts:
        return {}
    aux = np.concatenate(aux_parts)
    return {"frames": int(len(ds)), "drift_duty": round(float(aux[:, 0].mean()), 4),
            "nitro_duty": round(float(aux[:, 1].mean()), 4),
            "accel_duty": round(float(aux[:, 2].mean()), 4)}


# ---------------- 增量微调 ----------------
def run_finetune(args, report: dict) -> None:
    from qqracing.il.incremental import (BEST_MODEL, build_manifest, load_manifest, load_registry,
        promotion_gate, register_version, split_new_indices, stratified_replay, find_version)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    reg = load_registry()
    best_path = Path(args.init or (BEST_MODEL if BEST_MODEL.exists() else OUT / "il_ALL.pt"))
    if not best_path.exists():
        raise FileNotFoundError(f"没有可用的初始权重：{best_path}（先跑 --final 或指定 --init）")
    net, ck = _load_il_checkpoint(best_path, dev)
    base_version = reg.get("best_version")
    if not base_version and ck.get("version"):
        base_version = ck.get("version")
    print(f"[finetune] 初始权重 {best_path} | base_version={base_version} | lr={args.lr:.2e}")
    if args.freeze_blocks > 0:
        frozen = _freeze_blocks(net, args.freeze_blocks)
        print(f"  冻结前 {args.freeze_blocks} 个卷积块（{frozen} 个参数张量）")
    new_runs = [r for r in args.new_runs if r not in args.history_runs]
    new_subset: dict[str, list[int]] = {}
    new_train_total = 0
    val_runs: dict[str, list[int]] = {}
    manifests = {}
    for name in args.new_runs:
        m = load_manifest(name, rebuild=args.rebuild_manifest)
        manifests[name] = m
        if not m.get("usable"):
            print(f"  [skip] {name}: tier={m.get('tier')} reasons={m.get('run_reject_reasons')}")
            continue
        good = m.get("good_indices") or []
        tr_idx, va_idx = split_new_indices(name, good, args.val_ratio, seed=args.seed)
        if name in new_runs:
            new_subset[name] = tr_idx
            new_train_total += len(tr_idx)
        if va_idx:
            val_runs[name] = va_idx
    if new_train_total == 0:
        print("  [finetune] 没有可用的新数据，终止"); report["finetune"] = {"skipped": "no_usable_new_data"}; return
    # 回放：按新训练样本的比例从历史 good 中分层抽样（不与验证集重叠）
    hist_runs = list(args.history_runs)
    replay_target = int(round(new_train_total * args.replay_ratio))
    replay = stratified_replay(hist_runs, replay_target, seed=args.seed, force_rebuild=False)
    subset = dict(new_subset)
    for run, idxs in replay["indices"].items():
        subset.setdefault(run, []).extend(idxs)
    all_train_runs = [r for r in dict.fromkeys(list(args.new_runs) + list(replay["indices"].keys())) if subset.get(r)]
    ds_tr = SeqDS(all_train_runs, jitter=True, mask_hud=not args.no_mask_hud, subset=subset)
    print(f"[finetune] 新数据训练帧={new_train_total} | 历史回放={replay['count']} (目标 {replay_target}) | 总训练帧={len(ds_tr)}")
    # 固定回归基准：历史 held-out（ref_3613 等）+ 新数据留出帧
    ds_va_parts = []
    for r in args.benchmark_runs:
        ds_va_parts.append(SeqDS([r], mask_hud=not args.no_mask_hud))
    for r, idxs in val_runs.items():
        ds_va_parts.append(SeqDS([r], mask_hud=not args.no_mask_hud, subset={r: idxs}))
    if not ds_va_parts:
        ds_va_parts.append(SeqDS(args.benchmark_runs[:1] or hist_runs[:1], mask_hud=not args.no_mask_hud))
    # 拼接多个验证集为逐样本评估（保持每个基准独立指标）
    va_metrics = {}
    ds_va = ds_va_parts[0]
    res = _train_loop(net, ds_tr, ds_va, args, dev, "finetune")
    tr, va = res["train"], res["best_va"]
    # 完整门禁：所有基准逐一评估
    for part in ds_va_parts:
        dl = _make_loader(part, args.bs, args.workers, shuffle=False)
        m = run_epoch(net, dl, None, scaler_any(dev), dev, False, steer_w=args.steer_w)
        key = part.runs[0] if len(part.runs) == 1 else "mix_" + "+".join(part.runs[:2])
        va_metrics[key] = m
    # 基准 hold（固定回归集）取第一个基准的指标作为主门禁指标
    primary_key = ds_va_parts[0].runs[0] if ds_va_parts else None
    prim = va_metrics.get(primary_key, va)
    # base 指标：用初始权重在同一主基准上重算（与候选指标同分布，避免拿 in-sample 指标对比）
    base_net, _ = _load_il_checkpoint(best_path, dev)
    dl0 = _make_loader(ds_va_parts[0], args.bs, args.workers, shuffle=False)
    base_metrics = run_epoch(base_net, dl0, None, scaler_any(dev), dev, False, steer_w=args.steer_w)
    del base_net
    cand_live = _load_live(args.live_eval)
    base_live = _load_live(args.live_base)
    if base_live is None and base_metrics is not None:
        base_live = (find_version(reg, base_version) or {}).get("live") if base_version else None
    gate = promotion_gate(prim, base_metrics, cand_live, base_live, require_live=args.require_live)
    print(f"[finetune] best ep{res['best_ep']} stop={res['stop_reason']} | gate pass={gate['pass']}")
    if gate.get("reasons"):
        print(f"  门禁原因: {gate['reasons']}")
    # 版本登记（无论是否晋升都保存，便于回滚/审计）
    entry = {"mode": "finetune", "base_version": base_version, "runs": list(args.new_runs),
             "new_runs": list(new_runs), "replay_runs": list(replay["indices"].keys()),
             "new_frames": new_train_total, "replay_frames": replay["count"],
             "train_frames": len(ds_tr), "lr": args.lr, "freeze_blocks": args.freeze_blocks,
             "stop_reason": res["stop_reason"], "best_ep": res["best_ep"],
             "metrics": prim, "benchmark": primary_key, "metrics_by_bench": va_metrics, "gate": gate,
             "live": cand_live, "data_stats": _data_stats(ds_tr),
             "model_signature": _model_signature(), "early_stopping": bool(args.early_stop)}
    ckpt = _checkpoint(net, args, "FINETUNE", res["best_ep"], "finetune",
                       {"base_version": base_version, "new_runs": list(new_runs),
                        "replay_runs": list(replay["indices"].keys()), "freeze_blocks": args.freeze_blocks})
    vid, vp, reg = register_version(ckpt, entry)
    print(f"[finetune] 新版本已保存 -> {vid} ({vp})")
    promoted = False
    if gate["pass"]:
        from qqracing.il.incremental import promote_version
        promote_version(vid)
        promoted = True
        print(f"[finetune] 通过门禁，已晋升 {vid} -> il_best.pt")
        report["finetune_promoted_version"] = vid
    else:
        print("[finetune] 未通过门禁，保留旧最佳模型（新版本仅存档，可回滚/审计）")
    if not cand_live:
        print("[finetune] 提示：未提供实车指标（--live-eval），晋升仅依据离线验证；实车数据请补测后 --promote 复核")
    report["finetune"] = {"version": vid, "promoted": promoted, "base_version": base_version,
                          "gate": gate, "best_ep": res["best_ep"], "stop_reason": res["stop_reason"],
                          "metrics": prim, "metrics_by_bench": va_metrics, "history": res["history"]}
    report["summary"] = {"version": vid, "promoted": promoted, "gate_pass": gate["pass"],
                         "base_version": base_version, "stop_reason": res["stop_reason"]}


def scaler_any(dev: str):
    return torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))


# ---------------- 恢复训练（Resume） ----------------
def run_resume(args, report: dict) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    path = Path(args.resume)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = ILNet().to(dev)
    net.load_state_dict(ck["model"])
    state = ck.get("train_state") or {}
    start_ep = int(state.get("epoch", ck.get("best_ep", 0))) + 1
    runs = args.runs if args.runs else ck.get("runs") or ["ref_3097", "ref_3126", "ref_3365", "ref_3613"]
    ds_tr = SeqDS(runs, jitter=True, mask_hud=not args.no_mask_hud)
    if args.val_runs:
        ds_va = SeqDS(args.val_runs, mask_hud=not args.no_mask_hud)
    else:
        ds_va = SeqDS([runs[0]], mask_hud=not args.no_mask_hud)
    res = _train_loop(net, ds_tr, ds_va, args, dev, "resume", start_epoch=start_ep, resume_state=state)
    va = res["best_va"]
    report["resume"] = {"from": str(path), "start_epoch": start_ep, "epochs": args.epochs,
                        "best_ep": res["best_ep"], "stop_reason": res["stop_reason"], "val": va}
    ckpt = _checkpoint(net, args, ck.get("hold", "ALL"), res["best_ep"], "resume",
                       {"runs": runs, "resumed_from": str(path), "benchmark": args.benchmark_runs[0] if args.benchmark_runs else None,
                        "train_state": {"epoch": res.get("last_ep", start_ep + args.epochs - 1),
                                        "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                                                "random": random.getstate(), "numpy": np.random.get_state()},
                                        "optimizer": res["optimizer"], "scheduler": res["scheduler"],
                                        "scaler": res["scaler"], "ema": res["ema"], "ema_on": res["ema_on"]}})
    outp = OUT / f"il_resume_{time.strftime('%Y%m%d_%H%M%S')}.pt"
    torch.save(ckpt, outp)
    print(f"[resume] 已保存可继续恢复的训练状态 -> {outp}")
    report["resume"]["checkpoint"] = str(outp)


# ---------------- 入口 ----------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["ref_3097", "ref_3126", "ref_3365", "ref_3613"])
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--folds", action="store_true", help="leave-one-run-out")
    ap.add_argument("--final", action="store_true", help="全量训练")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steer-w", type=float, default=5.0, help="转向帧损失权重（对抗约八成直行先验）")
    ap.add_argument("--no-mask-hud", action="store_true", help="关闭 HUD 遮挡（仅用于泄漏对照）")
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    # 增量微调
    ap.add_argument("--finetune", action="store_true", help="加载最佳权重做增量微调")
    ap.add_argument("--new-runs", nargs="+", default=[])
    ap.add_argument("--history-runs", nargs="+", default=["ref_3097", "ref_3126", "ref_3365", "ref_3613"])
    ap.add_argument("--benchmark-runs", nargs="+", default=["ref_3613"])
    ap.add_argument("--replay-ratio", type=float, default=0.25)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--freeze-blocks", type=int, default=2)
    ap.add_argument("--init", default=None, help="初始权重（默认 il_best.pt，其次 il_ALL.pt）")
    ap.add_argument("--early-stop", dest="early_stop", action="store_true", default=None)
    ap.add_argument("--no-early-stop", dest="early_stop", action="store_false")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--live-eval", default=None)
    ap.add_argument("--live-base", default=None)
    ap.add_argument("--require-live", action="store_true")
    ap.add_argument("--rebuild-manifest", action="store_true")
    # 恢复训练
    ap.add_argument("--resume", default=None)
    # 版本管理
    ap.add_argument("--promote", default=None)
    ap.add_argument("--rollback", default=None)
    ap.add_argument("--list-versions", action="store_true")
    ap.add_argument("--full-trigger-check", action="store_true")
    ap.add_argument("--trigger-new-runs", nargs="*", default=None)
    args = ap.parse_args()
    if args.early_stop is None:
        args.early_stop = bool(args.finetune)
    _seed_all(args.seed)

    if args.prep:
        prep(args.runs); return

    if args.full_trigger_check:
        from qqracing.il.incremental import full_train_triggers
        res = full_train_triggers(args.trigger_new_runs)
        print(json.dumps(_clean_for_json(res), ensure_ascii=False, indent=2)); return

    if args.list_versions:
        from qqracing.il.incremental import load_registry
        reg = load_registry()
        print(json.dumps(_clean_for_json(reg), ensure_ascii=False, indent=2)); return

    if args.promote:
        from qqracing.il.incremental import (find_version, load_registry, promotion_gate, promote_version)
        reg = load_registry(); e = find_version(reg, args.promote)
        if e is None: raise SystemExit(f"version not found: {args.promote}")
        base_e = find_version(reg, reg.get("best_version")) if reg.get("best_version") else None
        cm, bm, bkey = _metrics_on_same_bench(e, base_e)
        gate = promotion_gate(cm, bm,
                              _load_live(args.live_eval), _load_live(args.live_base) or (base_e or {}).get("live"),
                              require_live=args.require_live)
        if bkey == "benchmark_mismatch":
            gate["pass"] = False
            gate["reasons"].append(f"benchmark_mismatch(cand={e.get('benchmark')}, base={(base_e or {}).get('benchmark')})")
            gate["notes"].append("基准不一致：先在相同基准复评，或用 --live-eval/--live-base 提供实车指标")
        elif bkey:
            gate["notes"].append(f"compared_on_benchmark:{bkey}")
        print(json.dumps(_clean_for_json(gate), ensure_ascii=False, indent=2))
        if gate["pass"]:
            promote_version(args.promote); print(f"已晋升 {args.promote} -> il_best.pt")
        else:
            print("门禁未通过，保留当前最佳模型")
        return

    if args.rollback:
        from qqracing.il.incremental import rollback_version
        bp = rollback_version(args.rollback); print(f"已回滚并晋升 {args.rollback} -> {bp}"); return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"runs": args.runs, "epochs": args.epochs, "mask_hud": not args.no_mask_hud, "folds": {}}
    if args.resume:
        run_resume(args, report)
    elif args.finetune:
        run_finetune(args, report)
    else:
        run_folds_and_final(args, report)
    rp = _save_report(report)
    print(f"\n报告 -> {rp}")


if __name__ == "__main__":
    main()