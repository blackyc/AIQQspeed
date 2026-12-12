"""键盘控制器：全部输入的唯一出口（SendInput 扫描码）。

约束：
- 只有本类可以发按键，其他模块不得直接调用 SendInput / keybd_event。
- press/release 幂等；release_all 在任何异常、失焦、超时、中止时都会被调用。
- F12 是硬停止键：控制循环每帧检查，命中即释放全部按键并抛 SafetyAbort。
"""
from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
INPUT_KEYBOARD = 1

VK_F12 = 0x7B
KEYEVENTF_UP = 0x0002


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG)),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("pad", ctypes.c_byte * 32)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


# 名称 -> (扫描码, 是否扩展键)
SCAN: dict[str, tuple[int, bool]] = {
    "UP": (0x48, True),
    "DOWN": (0x50, True),
    "LEFT": (0x4B, True),
    "RIGHT": (0x4D, True),
    "SHIFT": (0x2A, False),
    "CTRL": (0x1D, False),
    "SPACE": (0x39, False),
    "ENTER": (0x1C, False),
    "ESC": (0x01, False),
    "W": (0x11, False),
    "A": (0x1E, False),
    "S": (0x1F, False),
    "D": (0x20, False),
    "Q": (0x10, False),
    "E": (0x12, False),
    "TAB": (0x0F, False),
    "F1": (0x3B, False),
    "R": (0x13, False),
}


class SafetyAbort(RuntimeError):
    """硬停止（F12 / 失焦 / 外部中止）触发。"""


class KeyboardController:
    def __init__(self, kill_vk: int = VK_F12) -> None:
        self._pressed: set[str] = set()
        self._lock = threading.RLock()
        self._stop_flag = False
        self.kill_vk = kill_vk
        self.sent_count = 0
        self.release_all()  # 启动时先确保没有残留按键

    # ---------- 底层 ----------
    @staticmethod
    def _send(scan: int, extended: bool, up: bool) -> None:
        flags = KEYEVENTF_SCANCODE
        if extended:
            flags |= KEYEVENTF_EXTENDEDKEY
        if up:
            flags |= KEYEVENTF_KEYUP
        inp = INPUT(type=INPUT_KEYBOARD)
        inp.u.ki = KEYBDINPUT(0, scan, flags, 0, None)
        if user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT)) != 1:
            raise ctypes.WinError(ctypes.get_last_error())

    def _resolve(self, key: str) -> tuple[int, bool]:
        k = key.upper()
        if k not in SCAN:
            raise KeyError(f"未定义的按键: {key}")
        return SCAN[k]

    # ---------- 对外 ----------
    def press(self, key: str) -> None:
        with self._lock:
            k = key.upper()
            if k in self._pressed:
                return
            scan, ext = self._resolve(k)
            self._send(scan, ext, up=False)
            self._pressed.add(k)
            self.sent_count += 1

    def release(self, key: str) -> None:
        with self._lock:
            k = key.upper()
            if k not in self._pressed:
                return
            scan, ext = self._resolve(k)
            self._send(scan, ext, up=True)
            self._pressed.discard(k)
            self.sent_count += 1

    def release_all(self) -> None:
        with self._lock:
            for k in list(self._pressed):
                try:
                    scan, ext = self._resolve(k)
                    self._send(scan, ext, up=True)
                except Exception:
                    pass
                self._pressed.discard(k)

    def set_keys(self, keys: list[str]) -> None:
        """把按键集合设置为目标状态（多按少放）。"""
        with self._lock:
            want = {k.upper() for k in keys}
            for k in list(self._pressed):
                if k not in want:
                    self.release(k)
            for k in want:
                self.press(k)

    @property
    def pressed(self) -> tuple[str, ...]:
        return tuple(sorted(self._pressed))

    # ---------- 安全 ----------
    def stop(self) -> None:
        self._stop_flag = True
        self.release_all()

    def clear_stop(self) -> None:
        self._stop_flag = False

    @property
    def stopped(self) -> bool:
        return self._stop_flag

    def kill_switch_pressed(self) -> bool:
        return bool(user32.GetAsyncKeyState(self.kill_vk) & 0x8000)

    def check_safety(self, hwnd: int | None = None) -> None:
        """每帧调用：硬停止或失焦则先释放按键，再抛 SafetyAbort。"""
        if self.kill_switch_pressed():
            self.stop()
            raise SafetyAbort("F12 硬停止")
        if self._stop_flag:
            self.stop()
            raise SafetyAbort("外部中止")
        if hwnd is not None:
            from ..game.window import is_foreground

            if not is_foreground(hwnd):
                self.stop()
                raise SafetyAbort("游戏窗口失去焦点")

    def tap(self, key: str, hold: float = 0.05) -> None:
        self.press(key)
        time.sleep(hold)
        self.release(key)


# ---------- 物理键状态轮询（供录制人工演示用） ----------
# 中等完整性进程在前台窗口属于高完整性时会读不到 GetAsyncKeyState，
# 所以这个函数必须在提权桥里调用。
ACTIONS: dict[str, tuple[int, ...]] = {
    "accel": (0x26,),        # 只认 ↑；W 是小喷，单独记
    "nitro": (0x57,),        # W 小喷（与 ↑ 同时按，不松油门）
    "brake": (0x53, 0x28),   # S / DOWN
    "left": (0x41, 0x25),    # A / LEFT
    "right": (0x44, 0x27),   # D / RIGHT
    "drift": (0x10, 0x51),   # SHIFT / Q
    "item": (0x11, 0x45),    # CTRL / E
}


def poll_actions() -> dict[str, int]:
    """读当前真实按键状态（0/1）。需在提权上下文调用才可靠。"""
    return {
        name: int(any(user32.GetAsyncKeyState(vk) & 0x8000 for vk in vks))
        for name, vks in ACTIONS.items()
    }
