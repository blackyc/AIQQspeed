"""游戏窗口定位、焦点控制、客户区坐标。只读 + 焦点切换，不修改游戏。"""
from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass

import win32api
import win32con
import win32gui
import win32process

TITLE_KEYWORD = "QQ飞车"


@dataclass(frozen=True)
class ClientBox:
    left: int
    top: int
    width: int
    height: int

    def as_mss(self) -> dict:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}


def find_window(keyword: str = TITLE_KEYWORD) -> int | None:
    found: list[int] = []

    def cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd)
        if keyword in title:
            found.append(hwnd)

    win32gui.EnumWindows(cb, None)
    return found[0] if found else None


def window_pid(hwnd: int) -> int:
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    return pid


def client_box(hwnd: int) -> ClientBox:
    l, t, r, b = win32gui.GetClientRect(hwnd)
    sx, sy = win32gui.ClientToScreen(hwnd, (l, t))
    return ClientBox(sx, sy, abs(r - l), abs(b - t))


def is_foreground(hwnd: int) -> bool:
    return win32gui.GetForegroundWindow() == hwnd


def focus(hwnd: int, timeout: float = 2.0) -> bool:
    """把游戏窗口切到前台。若被系统拒绝，先模拟一次 Alt 键解除前台锁。"""
    if is_foreground(hwnd):
        return True
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
            win32api.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
            try:
                win32gui.SetForegroundWindow(hwnd)
            except Exception:
                pass
        if is_foreground(hwnd):
            return True
        time.sleep(0.05)
    return is_foreground(hwnd)


def move_onscreen(hwnd: int) -> None:
    """把窗口挪到完全可见（部分窗口会被放到屏幕外，导致截图截到黑边）。"""
    box = client_box(hwnd)
    sw = ctypes.windll.user32.GetSystemMetrics(0)
    sh = ctypes.windll.user32.GetSystemMetrics(1)
    need_x = box.left < 0 or box.left + box.width > sw
    need_y = box.top < 0 or box.top + box.height > sh
    if not need_x and not need_y:
        return
    x = max(0, min(box.left, sw - box.width))
    y = max(0, min(box.top, sh - box.height))
    win32gui.SetWindowPos(hwnd, 0, x, y, 0, 0, win32con.SWP_NOSIZE | win32con.SWP_NOZORDER)


def describe(hwnd: int) -> dict:
    box = client_box(hwnd)
    return {
        "hwnd": hwnd,
        "pid": window_pid(hwnd),
        "title": win32gui.GetWindowText(hwnd),
        "class": win32gui.GetClassName(hwnd),
        "client": (box.left, box.top, box.width, box.height),
        "foreground": is_foreground(hwnd),
    }
