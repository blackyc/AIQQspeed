"""油门/速度控制 + 卡墙复位。都是纯逻辑，可离线单测。"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ThrottleParams:
    target: float = 90.0  # 目标速度 km/h
    hyst: float = 6.0  # 回差，避免油门抖动
    keep_when_unknown: bool = True  # 读数丢失时保持上一次


class Throttle:
    def __init__(self, p: ThrottleParams | None = None) -> None:
        self.p = p or ThrottleParams()
        self._on = True

    def update(self, v: float | None) -> bool:
        p = self.p
        if v is None:
            return self._on if p.keep_when_unknown else True
        if v < p.target - p.hyst:
            self._on = True
        elif v > p.target + p.hyst:
            self._on = False
        return self._on


@dataclass
class StuckParams:
    arm_speed: float = 30.0  # 先要跑起来才武装（倒计时阶段是 0，不能武装）
    low_speed: float = 8.0
    hold_s: float = 2.0
    max_resets: int = 2


class StuckGuard:
    def __init__(self, p: StuckParams | None = None) -> None:
        self.p = p or StuckParams()
        self.max_seen = 0.0
        self._low_since: float | None = None
        self.resets = 0

    def update(self, v: float | None, now: float) -> bool:
        """返回 True 表示本帧应该按 R。"""
        p = self.p
        if v is not None:
            self.max_seen = max(self.max_seen, v)
        if self.max_seen < p.arm_speed:
            return False
        if v is not None and v < p.low_speed:
            if self._low_since is None:
                self._low_since = now
            if now - self._low_since >= p.hold_s and self.resets < p.max_resets:
                self.resets += 1
                self._low_since = None
                return True
        else:
            self._low_since = None
        return False
