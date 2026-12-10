"""抓帧器：抓游戏客户区。DX 游戏用桌面前台画面抓（PrintWindow 为黑屏）。"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import mss
import numpy as np

from ..game import window


def enable_dpi_awareness() -> None:
    """让抓帧/坐标与物理像素 1:1，避免 Windows 缩放导致截图与实际尺寸不符。"""
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


@dataclass
class Frame:
    image: np.ndarray  # BGR
    t: float  # monotonic 时间
    index: int


class Grabber:
    def __init__(self, hwnd: int) -> None:
        self.hwnd = hwnd
        self._sct = mss.MSS()
        self.box: window.ClientBox | None = None
        self.refresh_box()
        self._index = 0

    def refresh_box(self) -> None:
        self.box = window.client_box(self.hwnd)

    def grab(self) -> Frame:
        import time

        if self.box is None:
            self.refresh_box()
        raw = self._sct.grab(self.box.as_mss())
        img = np.frombuffer(raw.rgb, dtype=np.uint8).reshape(raw.height, raw.width, 3)[:, :, ::-1].copy()
        self._index += 1
        return Frame(image=img, t=time.monotonic(), index=self._index)

    def close(self) -> None:
        try:
            self._sct.close()
        except Exception:
            pass


def save(frame: Frame, path: str) -> None:
    cv2.imwrite(path, frame.image)
