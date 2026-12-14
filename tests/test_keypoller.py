"""KeyPoller 的事件捕获（无需游戏/桥）：用假按键源验证高频事件流。"""
from __future__ import annotations

import time

from tools.record_demo import KeyPoller


class FakeSrc:
    """按脚本返回按键状态：UP 一直按，RIGHT 在第 3~6 帧按下。"""

    def __init__(self) -> None:
        self.i = 0

    def read(self) -> dict[str, int]:
        self.i += 1
        return {"accel": 1, "right": int(3 <= self.i <= 6)}


def test_events_capture_transitions():
    p = KeyPoller(FakeSrc(), hz=200.0)
    p.start(time.monotonic())
    time.sleep(0.12)
    p.stop()
    kinds = [(k, v) for _, k, v in p.events]
    assert ("accel", 1) in kinds              # 起步就按下
    assert ("right", 1) in kinds              # 中途按下
    assert ("right", 0) in kinds              # 又抬起
    # accel 只应该有 1 个 down 事件（没有抖动）
    assert sum(1 for _, k, v in p.events if k == "accel" and v == 1) == 1


def test_timestamps_monotonic():
    p = KeyPoller(FakeSrc(), hz=200.0)
    p.start(time.monotonic())
    time.sleep(0.08)
    p.stop()
    ts = [t for t, _, _ in p.events]
    assert ts == sorted(ts)
    assert all(t >= 0 for t in ts)
