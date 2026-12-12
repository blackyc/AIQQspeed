"""重放时间轴逻辑单测（离线，不需要游戏）。"""
from __future__ import annotations

from qqracing.replay import Step, build_steps, key_duty, span


def rows(spec):
    """spec: [(t, {action: 0/1}), ...]"""
    return [{"t": t, **acts} for t, acts in spec]


def test_build_steps_dedupes_identical_states():
    r = rows([
        (0.0, {"accel": 0}),
        (0.05, {"accel": 1}),
        (0.10, {"accel": 1}),
        (0.15, {"accel": 1, "left": 1}),
        (0.20, {"accel": 1}),
    ])
    steps = build_steps(r)
    # 首步是「窗口起点的按键状态」——第一条记录 accel=0，所以是空集合
    assert [s.keys for s in steps] == [(), ("UP",), ("LEFT", "UP"), ("UP",)]
    # 时间以第一条记录为原点
    assert [round(s.t, 3) for s in steps] == [0.0, 0.05, 0.15, 0.2]


def test_build_steps_start_uses_pre_window_state():
    """从窗口中间开始时应沿用进入窗口前的按键状态，不凭空产生空步。"""
    r = rows([
        (1.0, {"accel": 1}),
        (1.5, {"accel": 1}),
        (2.0, {"accel": 1, "right": 1}),
    ])
    # 窗口从 rel=0.2 开始（t=1.2）：窗口前最后状态是 accel=1 -> 起点就是 UP
    steps = build_steps(r, start=0.2)
    assert steps[0].keys == ("UP",)
    assert abs(steps[0].t) < 1e-6
    assert steps[-1].keys == ("RIGHT", "UP")
    assert abs(steps[-1].t - 0.8) < 1e-6  # 2.0 - 1.0 - 0.2

    # 窗口从 rel=1.2 开始：此时右侧键已经按下，起点状态应为 RIGHT+UP
    late = build_steps(r, start=1.2)
    assert late[0].keys == ("RIGHT", "UP")
    assert len(late) == 1


def test_build_steps_scale_and_until():
    r = rows([(0.0, {"accel": 1}), (2.0, {"accel": 1, "left": 1}), (4.0, {"accel": 1})])
    steps = build_steps(r, scale=0.5)
    assert abs(steps[-1].t - 2.0) < 1e-6
    cut = build_steps(r, until=1.0)
    assert span(cut) <= 1.0 + 1e-6


def test_key_duty_accounts_for_intervals():
    steps = [Step(0.0, ("UP",)), Step(1.0, ("UP", "LEFT")), Step(2.0, ("UP",))]
    duty = key_duty(steps, 4.0)
    assert duty["UP"] == 1.0
    assert duty["LEFT"] == 0.25


def test_empty_rows():
    assert build_steps([]) == []
    assert span([]) == 0.0
    assert key_duty([], 10.0) == {}
