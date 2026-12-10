"""单次鼠标点击（仅用于房间 UI，例如“开始游戏”按钮）。比赛控制不使用鼠标。"""
import ctypes
import sys
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qqracing.game import window
from qqracing.vision.capture import enable_dpi_awareness

enable_dpi_awareness()
user32 = ctypes.WinDLL("user32", use_last_error=True)

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG)),
    ]


class _U(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("pad", ctypes.c_byte * 32)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


def click(sx: int, sy: int) -> None:
    sw = user32.GetSystemMetrics(0)
    sh = user32.GetSystemMetrics(1)
    ax = int(sx * 65535 / (sw - 1))
    ay = int(sy * 65535 / (sh - 1))
    for flags in (MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP):
        inp = INPUT(type=0)
        inp.u.mi = MOUSEINPUT(ax, ay, 0, flags, 0, None)
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        time.sleep(0.03)


if __name__ == "__main__":
    cx, cy = int(sys.argv[1]), int(sys.argv[2])
    hwnd = window.find_window()
    assert hwnd, "找不到游戏窗口"
    print("focus:", window.focus(hwnd))
    time.sleep(0.4)
    box = window.client_box(hwnd)
    sx, sy = box.left + cx, box.top + cy
    pos = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pos))
    print(f"click client({cx},{cy}) -> screen({sx},{sy}), restore cursor to ({pos.x},{pos.y})")
    click(sx, sy)
    time.sleep(0.2)
    user32.SetCursorPos(pos.x, pos.y)
