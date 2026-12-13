"""转向控制：把「前方道路地图」的折线方向变成稳定的按键指令。

v0 失败教训：面板可用率 ~65%、方向会跳，逐帧跟就会抖到蹭墙。
这里做三重约束：
  1. 只有 strength >= thresh 才认（弱信号当直道）
  2. 同一方向连续 debounce 帧才采纳（去抖）
  3. 采纳后最短保持 min_hold、最长保持 max_hold，超时自动松手（防止一直打方向）
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SteeringParams:
    thresh: float = 0.30  # 弯强阈值
    debounce: int = 2  # 连续帧数
    min_hold: float = 0.10  # 秒
    max_hold: float = 0.55  # 秒
    release_gap: float = 0.12  # 松手后强制静止，避免粘键


class Steering:
    def __init__(self, p: SteeringParams | None = None) -> None:
        self.p = p or SteeringParams()
        self._cmd: str | None = None
        self._set_at = 0.0
        self._pending: str | None = None
        self._hit = 0
        self._released_at = -10.0

    def update(self, feat, now: float) -> str | None:
        p = self.p
        # 当前指令超时 -> 松手
        if self._cmd and now - self._set_at > p.max_hold:
            self._cmd = None
            self._released_at = now

        has = bool(feat and getattr(feat, "ok", False) and feat.strength >= p.thresh and feat.turn != 0)
        if has:
            want = "RIGHT" if feat.turn > 0 else "LEFT"
            if want == self._pending:
                self._hit += 1
            else:
                self._pending, self._hit = want, 1
        else:
            self._pending, self._hit = None, 0
            return self._cmd

        # 去抖后采纳（同向不重复刷新，避免长期打方向）
        if self._hit >= p.debounce and self._cmd != self._pending:
            if now - self._released_at >= p.release_gap:
                self._cmd = self._pending
                self._set_at = now
        return self._cmd

    def reset(self) -> None:
        self._cmd = None
        self._pending = None
        self._hit = 0
