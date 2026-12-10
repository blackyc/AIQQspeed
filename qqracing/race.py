"""比赛流程封装：退出当前比赛 / 开始新一局 / 判断是否在比赛中。"""
from __future__ import annotations

import time

import numpy as np

from .bridge.client import Bridge

BTN_START = (65, 25)  # 房间左上角“开始游戏”
BTN_LEAVE = (764, 403)  # ESC 菜单“离开比赛”
BTN_CONFIRM = (543, 505)  # “确定”
BTN_ROOM_MENU = (0, 0)


def _hud_region(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return img[int(h * 0.80) : int(h * 0.97), int(w * 0.80) : int(w * 0.97)]


def in_race(b: Bridge) -> bool:
    """速度表区域有明显的圆形仪表盘高光 -> 判定在比赛中。"""
    img, _ = b.grab(scale=0.5)
    g = _hud_region(img)
    hsv = None
    import cv2

    hsv = cv2.cvtColor(g, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (10, 120, 120), (35, 255, 255))
    return float((orange > 0).mean()) > 0.02


def leave_race(b: Bridge, tries: int = 3) -> bool:
    b.focus()
    for _ in range(tries):
        b.release()
        b.tap("ESC", 0.08)
        time.sleep(0.8)
        b.click(*BTN_LEAVE)
        time.sleep(1.0)
        b.click(*BTN_CONFIRM)
        time.sleep(2.5)
        if not in_race(b):
            return True
    return not in_race(b)


BTN_CREATE_ROOM = (205, 25)  # 大厅“创建房间”
BTN_OK_CREATE = (583, 512)  # 创建房间对话框“确定”
BTN_CHANGE_MAP = (266, 22)  # 房间“更换地图”
BTN_OK_MAP = (583, 601)  # 选择地图对话框“确定”


def ensure_race(b: Bridge, wait: float = 11.5, arm: float = 2.5, key: str = "UP", room_wait: float = 2.0) -> bool:
    """从任意界面推进到"比赛中"：必要时重建房间并选老街管道。

    老街管道是房间上一次用的地图，选择地图对话框默认就选中它。
    """
    b.focus()
    if in_race(b):
        return True
    # 若在大厅：创建房间 -> 选地图 -> 开始
    b.click(*BTN_CREATE_ROOM)
    time.sleep(room_wait)
    b.click(*BTN_OK_CREATE)
    time.sleep(room_wait + 1.0)
    b.click(*BTN_CHANGE_MAP)
    time.sleep(1.8)
    b.click(*BTN_OK_MAP)
    time.sleep(2.0)
    b.click(*BTN_START)
    time.sleep(wait)
    t_end = time.monotonic() + arm
    while time.monotonic() < t_end:
        b.release()
        b.keys([key])
        time.sleep(0.2)
    return in_race(b)


def start_race(b: Bridge, wait: float = 10.5, arm: float = 2.5, key: str = "UP") -> None:
    b.focus()
    b.release()
    b.click(*BTN_START)
    time.sleep(wait)
    # GO 之前按下的键不会被引擎接受：反复刷新，确保 GO 后有一次真实 keydown
    t_end = time.monotonic() + arm
    while time.monotonic() < t_end:
        b.release()
        b.keys([key])
        time.sleep(0.2)
