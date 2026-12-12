"""界面阶段判别：房间 / 比赛中 / 其它（加载、结算、对话框）。

判据来源都是采集帧本身，不依赖内存：
  - 房间：左上「开始游戏」按钮模板匹配置信度高（房间独有，比赛中该区域是计时/赛道）
  - 比赛：右下速度表 HUD 橙色占比高 **且** 画面在动（排除房间静止 UI 误判）
  - 其它：都不满足
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
TPL = cv2.imread(str(_HERE / "tpl_start_btn.png"), cv2.IMREAD_COLOR) if (_HERE / "tpl_start_btn.png").exists() else None
TPL_RACE = cv2.imread(str(_HERE / "tpl_kmh.png"), cv2.IMREAD_COLOR) if (_HERE / "tpl_kmh.png").exists() else None


@dataclass
class Phase:
    name: str          # room / race / other
    room_score: float = 0.0
    hud_orange: float = 0.0
    motion: float = 0.0

    def __str__(self) -> str:
        return (f"{self.name}(room={self.room_score:.2f} hud={self.hud_orange:.3f} "
                f"mv={self.motion:.1f})")


def _fit(img: np.ndarray) -> np.ndarray:
    """模板按 1280x800 裁的：输入尺寸不符就先缩放，避免误判成 other。"""
    if img.shape[0] == 800 and img.shape[1] == 1280:
        return img
    return cv2.resize(img, (1280, 800), interpolation=cv2.INTER_AREA)


def room_score(img: np.ndarray) -> float:
    """「开始游戏」按钮的模板匹配分数。"""
    if TPL is None:
        return 0.0
    img = _fit(img)
    h, w = TPL.shape[:2]
    roi = img[: h + 12, : w + 12]
    if roi.shape[0] < h or roi.shape[1] < w or roi[:h, :w].shape != TPL.shape:
        return 0.0
    res = cv2.matchTemplate(roi, TPL, cv2.TM_CCOEFF_NORMED)
    return float(res.max())


def race_score(img: np.ndarray) -> float:
    """速度表「KM/H」字样模板匹配 —— 比赛独有，房间/跳舞舞台/加载界面都不匹配。

    实测：比赛中 0.91~1.00；房间 0.47；跳舞舞台 0.49~0.53；加载 0.53。
    """
    if TPL_RACE is None:
        return 0.0
    H0, W0 = img.shape[:2]
    sx, sy = W0 / 1280.0, H0 / 800.0
    tpl = TPL_RACE
    tw, th = max(6, int(tpl.shape[1] * sx)), max(4, int(tpl.shape[0] * sy))
    tpl_s = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
    roi = img[int(700 * sy):int(790 * sy), int(1080 * sx):int(1280 * sx)]
    off_x, off_y = 700, 790  # 占位，避免误用
    del off_x, off_y
    needle = TPL_RACE
    # 在右下角局部搜索，容忍 HUD 轻微位移
    if roi.shape[0] < th or roi.shape[1] < tw:
        return 0.0
    res = cv2.matchTemplate(roi, tpl_s, cv2.TM_CCOEFF_NORMED)
    return float(res.max())


def hud_orange(img: np.ndarray) -> float:
    """右下 HUD（速度表）橙色占比。"""
    h, w = img.shape[:2]
    g = img[int(h * 0.80):int(h * 0.97), int(w * 0.80):int(w * 0.97)]
    hsv = cv2.cvtColor(g, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (10, 120, 120), (35, 255, 255))
    return float((mask > 0).mean())


def motion_score(prev: np.ndarray | None, img: np.ndarray) -> float:
    if prev is None or prev.shape != img.shape:
        return 0.0
    return float(cv2.absdiff(prev, img).mean())


def detect(img: np.ndarray, prev: np.ndarray | None = None,
           room_thr: float = 0.70, hud_thr: float = 0.02, motion_thr: float = 1.5) -> Phase:
    rs = room_score(img)
    ho = hud_orange(img)
    mv = motion_score(prev, img)
    if rs >= room_thr:
        return Phase("room", rs, ho, mv)
    if race_score(img) > 0.80:
        return Phase("race", rs, ho, mv)
    return Phase("other", rs, ho, mv)
