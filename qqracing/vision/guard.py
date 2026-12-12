"""采集健康检查：拦住脏帧与环境异常，避免脏数据污染训练集。

两级判定：
  - 硬规则（ok=False，训练必须丢弃）：尺寸不符 / 全黑 / 画面冻结 / 游戏最小化 /
    前台不是游戏 / 客户区被其它窗口遮挡
  - 软指标（只记录，训练前筛）：亮度、对比度、边缘密度、帧间差

用法：
    from qqracing.vision.guard import CaptureGuard
    g = CaptureGuard()
    h = g.check(frame)          # h.ok / h.reasons / h.metrics
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

try:
    import win32gui
except ImportError:  # pragma: no cover
    win32gui = None


@dataclass
class Health:
    ok: bool = True
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    t: float = field(default_factory=time.monotonic)

    def add(self, reason: str) -> None:
        self.ok = False
        if reason not in self.reasons:
            self.reasons.append(reason)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "reasons": self.reasons, "metrics": self.metrics}


DEFAULTS = {
    "expect_size": None,       # (w, h)；None = 首帧自适应
    "black_mean": 4.0,         # 全黑阈值
    "black_ratio": 0.97,       # 近黑像素占比阈值
    "frozen_diff": 0.6,        # 帧间平均绝对差（0-255）低于此视为静止
    "frozen_frames": 300,      # 连续完全静止多少帧才怀疑采集断流（5s@60fps）
    "frozen_hard": False,      # 静止默认只记指标不判脏（大厅/暂停本来就不动）
    "min_std": 6.0,            # 全局标准差过低 = 纯色/白屏
    "check_env": True,         # 是否检查窗口遮挡/前台
    "require_foreground": True,  # 游戏必须前台，否则输入会打错窗口
    "env_every": 10,           # 每 N 帧做一次环境检查（开销大）
}


class CaptureGuard:
    def __init__(self, hwnd: int | None = None, **kw) -> None:
        self.cfg = {**DEFAULTS, **kw}
        self.hwnd = hwnd
        self._prev: np.ndarray | None = None
        self._static = 0
        self._n = 0
        self._env_cache: list[str] = []
        self._last_client: tuple[int, int, int, int] | None = None

    # ---------- 窗口环境 ----------
    def _resolve_hwnd(self) -> int | None:
        if self.hwnd and win32gui and win32gui.IsWindow(self.hwnd):
            return self.hwnd
        if win32gui is None:
            return None
        self.hwnd = win32gui.FindWindow("GAMEAPP", None) or self.hwnd
        return self.hwnd

    def env_reasons(self) -> list[str]:
        """游戏窗口层面的异常：最小化 / 失焦 / 被遮挡 / 客户区变化。"""
        if not self.cfg["check_env"] or win32gui is None:
            return []
        hwnd = self._resolve_hwnd()
        if not hwnd:
            return ["game_window_missing"]
        out: list[str] = []
        if win32gui.IsIconic(hwnd):
            out.append("game_minimized")
        if self.cfg["require_foreground"] and win32gui.GetForegroundWindow() != hwnd:
            out.append("not_foreground")
        try:
            l, t, r, b = win32gui.GetClientRect(hwnd)
            ox, oy = win32gui.ClientToScreen(hwnd, (0, 0))
            cur = (ox, oy, r - l, b - t)
            if self._last_client and cur[2:] != self._last_client[2:]:
                out.append("client_resized")
            self._last_client = cur
            # 3x3 采样点，看是否被别的窗口盖住
            covered = 0
            for fy in (0.2, 0.5, 0.8):
                for fx in (0.2, 0.5, 0.8):
                    x = ox + int(cur[2] * fx)
                    y = oy + int(cur[3] * fy)
                    top = win32gui.WindowFromPoint((x, y))
                    if top and win32gui.GetAncestor(top, 2) != hwnd:
                        covered += 1
            if covered >= 5:
                out.append("occluded")
            elif covered:
                out.append("partially_occluded")
        except Exception:  # noqa: BLE001
            pass
        return out

    # ---------- 帧检查 ----------
    def check(self, frame, hwnd: int | None = None) -> Health:
        if hwnd:
            self.hwnd = hwnd
        img = frame.image if hasattr(frame, "image") else frame
        h = Health()
        self._n += 1

        exp = self.cfg["expect_size"]
        if exp is None:
            self.cfg["expect_size"] = (img.shape[1], img.shape[0])
        elif (img.shape[1], img.shape[0]) != tuple(exp):
            h.add("size_mismatch")

        # 降采样后统计，1280x800 -> 320x200，开销 <0.3ms
        small = img[::4, ::4]
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        mean = float(gray.mean())
        std = float(gray.std())
        dark_ratio = float((gray < 12).mean())
        h.metrics.update({"mean": round(mean, 1), "std": round(std, 1),
                          "dark_ratio": round(dark_ratio, 3)})

        if mean < self.cfg["black_mean"] or dark_ratio > self.cfg["black_ratio"]:
            h.add("black_frame")
        if std < self.cfg["min_std"]:
            h.add("flat_frame")

        edges = cv2.Canny(gray, 60, 160)
        h.metrics["edge_density"] = round(float((edges > 0).mean()), 4)

        if self._prev is not None and self._prev.shape == gray.shape:
            diff = float(cv2.absdiff(gray, self._prev).mean())
            h.metrics["frame_diff"] = round(diff, 2)
            if diff < self.cfg["frozen_diff"]:
                self._static += 1
            else:
                self._static = 0
            if self._static >= self.cfg["frozen_frames"]:
                h.metrics["static_frames"] = self._static
                if self.cfg["frozen_hard"]:
                    h.add("frozen")
        self._prev = gray

        if self._n % self.cfg["env_every"] == 1:
            self._env_cache = self.env_reasons()
        for r in self._env_cache:
            h.add(r)

        h.metrics["n"] = self._n
        return h


class GuardedGrabber:
    """带健康检查的采集器：grab() 同时返回帧与判定。

        src = GuardedGrabber(backend="vcam", size=(1280, 800))
        for frame, health in src.frames():
            if not health.ok:
                continue          # 丢弃脏帧，不写入训练集
            ...
    """

    def __init__(self, backend: str = "vcam", size: tuple[int, int] = (1280, 800), **kw) -> None:
        from .obs import ObsGrabber

        self.grabber = ObsGrabber(backend=backend, size=size)
        self.guard = CaptureGuard(expect_size=size, **kw)
        self._hwnd = None

    def grab(self):
        fr = self.grabber.grab()
        return fr, self.guard.check(fr, self._hwnd)

    def frames(self, limit: int | None = None):
        n = 0
        while limit is None or n < limit:
            fr, h = self.grab()
            n += 1
            yield fr, h

    def close(self) -> None:
        self.grabber.close()

    def __enter__(self) -> "GuardedGrabber":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
