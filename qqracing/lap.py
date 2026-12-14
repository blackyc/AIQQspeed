"""圈速计时：只靠 HUD 出现/消失两个视觉事件，不读数字、不读指针。

    HUD（速度表）首次出现  → t0（含倒计时，固定偏移）
    HUD 连续消失 FINISH_MISS 帧 → t1（完赛进结算）

lap_time = (t1 - t0) - OFFSET，OFFSET 用一次人工圈对游戏内成绩校准后写死。
好处：判据只有「模板匹配分数」，稳定、不漂移；代价是需要一次校准。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .vision.ui import race_score

FINISH_MISS = 8
CALIB = Path(__file__).resolve().parents[1] / "data" / "lap_calib.json"


@dataclass
class LapTimer:
    offset: float = 0.0
    calibrated: bool = False
    t_go: float | None = None
    t_finish: float | None = None
    miss: int = 0
    events: list = field(default_factory=list)

    @classmethod
    def load(cls) -> "LapTimer":
        """⚠️ 没有标定文件时宁可返回「测不出」，也不要用 offset=0 编一个圈速。

        历史教训（2026-12-14 审计）：`data/lap_calib.json` 被清理后，offset 静默变 0，
        lap 变成「HUD 出现→消失」的墙钟差（含倒计时与结算）；一次中途重撞导致模板失配，
        就会写出比人工纪录还快的假成绩（best.json 26.91）。宁缺毋滥。
        """
        off, ok = 0.0, False
        if CALIB.exists():
            try:
                off = float(json.loads(CALIB.read_text(encoding="utf-8"))["offset"])
                ok = True
            except Exception:  # noqa: BLE001
                ok = False
        if not ok:
            print(f"[LapTimer] 缺标定 {CALIB} -> 本轮只记录原始时长(raw)，不给 lap_time。"
                  f" 用 --calibrate <游戏内圈速> 校准一次即可。")
        return cls(offset=off, calibrated=ok)

    def save_offset(self, offset: float) -> None:
        self.offset = offset
        self.calibrated = True
        CALIB.parent.mkdir(parents=True, exist_ok=True)
        CALIB.write_text(json.dumps({"offset": round(offset, 3),
                                     "note": "measured_lap - game_lap，用人工圈校准"},
                                    ensure_ascii=False, indent=2), encoding="utf-8")

    def update(self, img: np.ndarray) -> str:
        """喂一帧，返回 wait / running / finished。"""
        rs = race_score(img)
        now = time.monotonic()
        if rs > 0.80:
            self.miss = 0
            if self.t_go is None:
                self.t_go = now
                self.events.append(("go", now))
                return "running"
            return "running"
        if self.t_go is not None and self.t_finish is None:
            self.miss += 1
            if self.miss >= FINISH_MISS:
                self.t_finish = now
                self.events.append(("finish", now))
                return "finished"
        return "wait" if self.t_go is None else "running"

    @property
    def raw(self) -> float | None:
        if self.t_go is None or self.t_finish is None:
            return None
        return self.t_finish - self.t_go

    @property
    def lap_time(self) -> float | None:
        if not self.calibrated:
            return None
        r = self.raw
        return None if r is None else max(0.0, r - self.offset)
