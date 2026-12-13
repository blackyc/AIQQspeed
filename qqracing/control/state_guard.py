"""比赛状态守卫：只在「比赛中」注入按键，其余时刻一律全释放。

之前的坑：比赛结束后脚本继续按键，会把按键打进房间 UI / 聊天框。
这里用视觉阶段判别 + 去抖，退出比赛 1.2s 内必然全释放。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Guard:
    enter_frames: int = 3  # 连续判为 race 才进入
    exit_frames: int = 8  # 连续非 race 才退出（约 0.25s@30Hz）
    _in: bool = False
    _hit: int = 0
    _miss: int = 0
    entered_at: float | None = None
    exited_at: float | None = None
    history: list[str] = field(default_factory=list)

    def update(self, phase_name: str, now: float) -> bool:
        if phase_name == "race":
            self._miss = 0
            self._hit += 1
            if not self._in and self._hit >= self.enter_frames:
                self._in = True
                self.entered_at = now
        else:
            self._hit = 0
            self._miss += 1
            if self._in and self._miss >= self.exit_frames:
                self._in = False
                self.exited_at = now
        return self._in

    @property
    def active(self) -> bool:
        return self._in
