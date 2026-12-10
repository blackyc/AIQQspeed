"""视觉跑圈策略。

信号：
- offset：近端路中心相对画面中线的偏移（>0 路在右）
- left/right：走廊左右边界（归一化 x）
控制思想（老街管道是方形顺时针环，弯道基本向右）：
1. 正常情况下跟着走廊中心走。
2. 走廊变窄 / 左边贴墙 -> 立刻向右（外侧墙逼着打方向 = 进弯）。
3. 出现明显右弯（bend>阈值）-> 提前向右。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .vision import road


@dataclass
class Params:
    dz: float = 0.10  # 中心死区
    wall_x: float = 0.20  # 左边墙越过这条线就向右
    narrow_w: float = 0.38  # 走廊宽度小于该值视为贴墙
    bend_r: float = 0.30  # 远端向右偏多少算"要进弯"
    smooth: int = 3


class RoadFollower:
    def __init__(self, p: Params | None = None) -> None:
        self.p = p or Params()
        self.hist_off: list[float] = []
        self.hist_bend: list[float] = []

    def keys(self, frame: np.ndarray) -> tuple[list[str], dict]:
        info = road.analyze(frame)
        self.hist_off.append(info.offset)
        self.hist_bend.append(info.bend)
        for h in (self.hist_off, self.hist_bend):
            if len(h) > self.p.smooth:
                h.pop(0)
        off = float(np.mean(self.hist_off))
        bend = float(np.mean(self.hist_bend))

        keys = ["UP"]
        why = "straight"
        if not info.ok:
            keys = ["UP"]
            why = "no_road"
        else:
            if info.width < self.p.narrow_w or info.left < self.p.wall_x:
                keys.append("RIGHT")
                why = "wall"
            elif bend > self.p.bend_r:
                keys.append("RIGHT")
                why = "bend"
            elif off > self.p.dz:
                keys.append("RIGHT")
                why = "offset"
            elif off < -self.p.dz:
                keys.append("LEFT")
                why = "offset"
        snap = {
            "off": round(off, 3),
            "bend": round(bend, 3),
            "wid": round(info.width, 2),
            "left": round(info.left, 2),
            "right": round(info.right, 2),
            "conf": round(info.conf, 2),
            "why": why,
        }
        return keys, snap
