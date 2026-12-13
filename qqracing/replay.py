"""按时间轴重放人工演示的按键序列（纯逻辑，可离线单测）。

设计要点（对齐 v2 计划「阶段 0.2」）：
- **按绝对时刻调度**：每一步的目标时刻都是 t0 + t_step，不做累计 sleep，
  避免采样抖动被累加（demo 实测 dt 中位 63ms，累计误差能到几百 ms）。
- 相邻相同按键集合合并，减少注入次数。
- 时间基准可缩放（--scale 用于慢放观察）。
"""
from __future__ import annotations

from dataclasses import dataclass

# 动作名 -> 物理键（与 controller/keyboard.SCAN 的键名一致）
DEFAULT_KEYS: dict[str, str] = {
    "accel": "UP",
    "nitro": "W",
    "brake": "DOWN",
    "left": "LEFT",
    "right": "RIGHT",
    "drift": "SHIFT",
    "item": "CTRL",
}


@dataclass(frozen=True)
class Step:
    t: float  # 相对重放起点（秒）
    keys: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.t:7.3f}s {list(self.keys)}"


def build_steps(
    rows: list[dict],
    keys_map: dict[str, str] | None = None,
    start: float = 0.0,
    until: float | None = None,
    scale: float = 1.0,
    include: tuple[str, ...] | None = None,
) -> list[Step]:
    """把 demo.jsonl 的行转成「时刻 -> 按键集合」的步骤表。

    只在按键集合发生变化时产生一步；时间轴原点 = 第一条记录。
    """
    km = keys_map or DEFAULT_KEYS
    names = tuple(include or tuple(km))
    if not rows:
        return []

    def keys_of(r: dict) -> tuple[str, ...]:
        return tuple(sorted(km[a] for a in names if r.get(a)))

    t_first = float(rows[0].get("t", 0.0))
    # 窗口起点处的按键状态（来自窗口之前的最后一条记录）
    state_at_start: tuple[str, ...] = ()
    for r in rows:
        if float(r.get("t", 0.0)) - t_first < start:
            state_at_start = keys_of(r)
        else:
            break

    steps: list[Step] = [Step(t=0.0, keys=state_at_start)]
    last = state_at_start
    for r in rows:
        rel = float(r.get("t", 0.0)) - t_first
        if rel < start:
            continue
        if until is not None and rel > until:
            break
        keys = keys_of(r)
        if keys != last:
            steps.append(Step(t=max(0.0, (rel - start) * scale), keys=keys))
            last = keys
    return steps


def span(steps: list[Step]) -> float:
    return steps[-1].t if steps else 0.0


def key_duty(steps: list[Step], end: float) -> dict[str, float]:
    """统计每个键在 [0,end] 内的按住占比，用于和录制端交叉校验。"""
    if not steps or end <= 0:
        return {}
    acc: dict[str, float] = {}
    marks = list(steps) + [Step(t=end, keys=())]
    for s, nxt in zip(marks, marks[1:]):
        lo, hi = max(0.0, s.t), max(0.0, min(nxt.t, end))
        dur = max(0.0, hi - lo)
        for k in s.keys:
            acc[k] = acc.get(k, 0.0) + dur
    return {k: round(v / end, 3) for k, v in acc.items()}


def build_steps_from_keys(rows: list[dict], t_anchor: float | None = None, scale: float = 1.0,
                          until: float | None = None) -> list[Step]:
    """从 60fps 键位记录（内置录像提取）构造时间轴。

    rows: [{"t": 秒, "keys": ["UP","W",...]}, ...]
    t_anchor: 时间原点；默认取第一次出现油门(UP)的时刻（=GO）
    """
    if not rows:
        return []
    rows = sorted(rows, key=lambda r: float(r["t"]))
    if t_anchor is None:
        t_anchor = next((float(r["t"]) for r in rows if "UP" in r.get("keys", [])), float(rows[0]["t"]))
    steps: list[Step] = []
    last: tuple[str, ...] | None = None
    for r in rows:
        rel = (float(r["t"]) - t_anchor) * scale
        if rel < 0:
            continue
        if until is not None and rel > until:
            break
        keys = tuple(sorted(str(k).upper() for k in r.get("keys", [])))
        if keys != last:
            steps.append(Step(t=max(0.0, rel), keys=keys))
            last = keys
    return steps
