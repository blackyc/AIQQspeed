"""IL 模型：分轴池化（保留横向精度）+ 多任务头。

为什么不用 AdaptiveAvgPool2d((2,3))：v3 的转向就是死在把 20×11 压成 2×3，
横向（X）分辨率只剩 3 格，路宽 5% 的偏差直接抹平。

这里改成两路池化：
    steer 头：只压 Y，保留全部 X 列（1×20）—— 横向定位不丢
    aux  头：压到 4×6 —— 漂移/油门/小喷只需要粗空间
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ILNet(nn.Module):
    def __init__(self, in_ch: int = 32, width: int = 48, n_aux: int = 3, p_drop: float = 0.1) -> None:
        super().__init__()

        def blk(i: int, o: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
            )

        c = width * 4
        self.features = nn.Sequential(
            blk(in_ch, width), blk(width, width), blk(width, c), blk(c, c),
        )
        self.pool_steer = nn.AdaptiveAvgPool2d((1, 20))    # 保留 X
        self.pool_aux = nn.AdaptiveAvgPool2d((4, 6))
        self.drop = nn.Dropout(p_drop)
        self.trunk_steer = nn.Sequential(nn.Flatten(), nn.Linear(c * 20, 128), nn.ReLU(inplace=True))
        self.trunk_aux = nn.Sequential(nn.Flatten(), nn.Linear(c * 24, 128), nn.ReLU(inplace=True))
        self.h_steer = nn.Linear(128, 1)
        self.h_aux = nn.Linear(128, n_aux)                 # drift / boost / accel

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.features(x)
        s = self.trunk_steer(self.pool_steer(f))
        a = self.trunk_aux(self.pool_aux(f))
        s = self.drop(s)
        a = self.drop(a)
        return torch.tanh(self.h_steer(s)).squeeze(1), self.h_aux(a)   # steer∈[-1,1], aux logits
