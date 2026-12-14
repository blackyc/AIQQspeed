"""行为克隆训练：帧序列 -> 6 个动作的概率。

    python -m tools.train_bc --epochs 30
    python -m tools.train_bc --epochs 60 --val 0.2 --size 160x90

数据量少时只用来验证管线是否通（能否过拟合），不代表可用模型。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from qqracing.bc.data import ACTIONS, DemoDataset

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "models"


class BCNet(nn.Module):
    """轻量 CNN + 本体感觉支路（历史动作 + 速度）。"""

    def __init__(self, in_ch: int = 9, n_out: int = 6, width: int = 32, n_feat: int = 0) -> None:
        super().__init__()
        def block(i, o, s=2):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, s, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            )
        self.features = nn.Sequential(
            block(in_ch, width), block(width, width * 2), block(width * 2, width * 4),
            block(width * 4, width * 4),
            nn.AdaptiveAvgPool2d((2, 3)),
        )
        self.n_feat = n_feat
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.2),
            nn.Linear(width * 4 * 6 + n_feat, n_out),
        )

    def forward(self, x: torch.Tensor, f: torch.Tensor | None = None) -> torch.Tensor:
        z = self.features(x).flatten(1)
        if self.n_feat:
            if f is None:
                f = torch.zeros((z.shape[0], self.n_feat), device=z.device)
            z = torch.cat([z, f.float()], dim=1)
        return self.head(z)


def split_by_time(ds: DemoDataset, val: float) -> tuple[Subset, Subset]:
    """按时间切分（后段做验证），避免相邻帧跨集泄漏。"""
    n = len(ds)
    k = max(1, int(n * val))
    return Subset(ds, range(0, n - k)), Subset(ds, range(n - k, n))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--amp", action="store_true", default=True, help="混合精度（默认开）")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--size", default="320x180")
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--multiscale", action="store_true", default=True,
                    help="多尺度时序窗口(0/50/..800ms)，大幅提升前瞻")
    ap.add_argument("--no-multiscale", dest="multiscale", action="store_false")
    ap.add_argument("--dirs", default=None, help="逗号分隔的 demo 目录名（空=默认人工作品）")
    ap.add_argument("--init", default=None, help="从该权重热启动（微调）")
    ap.add_argument("--tag", default=None, help="模型文件名后缀标记")
    ap.add_argument("--proprio", action="store_true", help="启用本体感觉支路（实验证明更差，默认关）")
    ap.add_argument("--grip", action="store_true", help="抓地模式：把漂移/喷气/道具标签清零")
    ap.add_argument("--state", action="store_true", help="喂入隐藏状态（路面几何 4 维）")
    ap.add_argument("--no-val", action="store_true", help="跳过验证（进化微调用，快 30%）")
    ap.add_argument("--mask", action="store_true", default=True, help="把路面掩码当第4通道")
    ap.add_argument("--no-mask", dest="mask", action="store_false")
    ap.add_argument("--skip-start", type=float, default=0.0,
                    help="跳过每条演示开头 N 秒（起步点飘这类失败示范不要学）")
    a = ap.parse_args()
    w, h = (int(x) for x in a.size.lower().split("x"))

    a.size_list = [w, h]
    from qqracing.bc.data import MULTI_OFFSETS

    offsets = MULTI_OFFSETS if a.multiscale else None
    from qqracing.bc.data import DEMOS as _DEMOS

    dirs = [ _DEMOS / d.strip() for d in a.dirs.split(",") ] if a.dirs else None
    ds = DemoDataset(window=a.window, size=(w, h), skip_start=a.skip_start, offsets=offsets,
                     use_mask=a.mask, dirs=dirs, include_selfplay=bool(dirs), grip_only=a.grip,
                     use_state=a.state)
    summ = ds.summary()
    print("数据集:", json.dumps(summ, ensure_ascii=False))
    if len(ds) < 50:
        raise SystemExit(f"样本太少（{len(ds)}），先录完整圈")
    tr, va = split_by_time(ds, a.val)
    print(f"train {len(tr)} | val {len(va)}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    per = 4 if a.mask else 3
    n_in = per * (len(offsets) if offsets else a.window)
    print(f"输入通道 {n_in}（{'多尺度 '+str(len(offsets))+' 帧' if offsets else str(a.window)+' 帧连续'}"
          f"{' + 掩码' if a.mask else ''}）")
    if a.state:
        n_feat = 4
    elif a.proprio:
        n_feat = 1 + 3 * len(ACTIONS)
    else:
        n_feat = 0
    if n_feat:
        print(f"附加上下文特征 {n_feat} 维" + ("（隐藏状态: 横向偏移/航向/路宽/可信度）" if a.state else "（本体感觉）"))
    net = BCNet(in_ch=n_in, n_out=len(ACTIONS), width=a.width, n_feat=n_feat).to(dev)
    if a.init:
        ic = torch.load(a.init, map_location="cpu")
        net.load_state_dict(ic["model"])
        print("热启动:", a.init)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)

    # 类别极不平衡（drift/brake 常为 0），用 pos_weight 压住"全 0 预测"
    duty = torch.tensor([summ["duty"][k] for k in ACTIONS], device=dev).clamp(0.01, 0.99)
    pos_weight = ((1 - duty) / duty).clamp(0.2, 20.0)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    nw = int(os.environ.get("BC_WORKERS", "0"))   # 掩码通道时 worker 会卡，默认单进程
    kw = dict(num_workers=nw, pin_memory=False, persistent_workers=nw > 0,
              prefetch_factor=4 if nw > 0 else None)
    dl_tr = DataLoader(tr, batch_size=a.bs, shuffle=True, drop_last=True, **kw)
    dl_va = DataLoader(va, batch_size=a.bs, shuffle=False, **kw)
    print(f"DataLoader workers={nw} | device={dev}")

    best = 1e9
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = OUT / f"bc_{time.strftime('%Y%m%d_%H%M%S')}.pt"
    scaler = torch.amp.GradScaler("cuda", enabled=(a.amp and dev == "cuda"))
    aug = True
    from tqdm import tqdm

    bar = tqdm(total=a.epochs, desc="训练", unit="轮", ncols=90, dynamic_ncols=False)
    from tqdm import tqdm

    bar = tqdm(total=a.epochs, desc="训练", unit="轮", ncols=96, mininterval=0.3)
    for ep in range(1, a.epochs + 1):
        t_ep = time.time()
        net.train()
        tl = 0.0
        for x, y, ft in dl_tr:
            x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
            if aug:
                x = (x * torch.empty(1, 1, 1, 1, device=dev).uniform_(0.85, 1.15)).clamp_(0, 1)
            y = y.to(dev, non_blocking=True)
            ft = ft.to(dev, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(a.amp and dev == "cuda"), dtype=torch.float16):
                loss = lossf(net(x, ft), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(x)
        tl /= max(1, len(tr))

        net.eval()
        vl, correct, total = 0.0, np.zeros(len(ACTIONS)), 0
        if not a.no_val:
            with torch.no_grad():
                for x, y, ft in dl_va:
                    x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
                    y = y.to(dev, non_blocking=True)
                    logit = net(x, ft.to(dev, dtype=torch.float32))
                    vl += lossf(logit, y).item() * len(x)
                    pred = (torch.sigmoid(logit) > 0.5).float()
                    correct += (pred == y).sum(0).cpu().numpy()
                    total += len(y)
            vl /= max(1, len(va))
            acc = correct / max(1, total)
            if vl < best:
                best = vl
                torch.save({"model": net.state_dict(), "args": {**{k: v for k, v in vars(a).items() if k != "size_list"},
                              "size": [w, h], "offsets": offsets, "in_ch": n_in, "n_feat": n_feat},
                            "duty": summ["duty"], "actions": ACTIONS}, ckpt)
        else:
            # 跳过验证：直接保存最新权重（进化微调用）
            torch.save({"model": net.state_dict(), "args": {**{k: v for k, v in vars(a).items() if k != "size_list"},
                          "size": [w, h], "offsets": offsets, "in_ch": n_in, "n_feat": n_feat},
                        "duty": summ["duty"], "actions": ACTIONS}, ckpt)

        bar.update(1)
        bar.set_postfix(loss=f"{tl:.4f}", val=("skip" if a.no_val else f"{vl:.4f}"),
                        spd=f"{time.time() - t_ep:.1f}s")
        if ep % 5 == 0 or ep == 1:
            bar.write(f"  ep{ep:3d} loss {tl:.4f}" + ("" if a.no_val else f" val {vl:.4f} "
                      "acc " + " ".join(f"{k}:{v:.2f}" for k, v in zip(ACTIONS, acc))))
    bar.close()


    print(f"\n最佳 val {best:.4f} -> {ckpt}")
    print("注意：accel 基线只需常输出 1 就能到 "
          f"{summ['duty']['accel']:.2f}，准确率不作为唯一指标")


if __name__ == "__main__":
    main()
