"""桥接上下文：给 task 模块使用的工具集合（键盘、抓帧、窗口、只读内存）。"""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

from ..controller.keyboard import KeyboardController, SafetyAbort
from ..game import window
from ..vision.capture import Grabber

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010

# ---- Win32 内存 API 原型 ----
k32.OpenProcess.restype = wintypes.HANDLE
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.CloseHandle.restype = wintypes.BOOL
k32.CloseHandle.argtypes = [wintypes.HANDLE]
k32.ReadProcessMemory.restype = wintypes.BOOL
k32.ReadProcessMemory.argtypes = [
    wintypes.HANDLE,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
]
k32.VirtualQueryEx.restype = ctypes.c_size_t
k32.VirtualQueryEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
k32.QueryFullProcessImageNameW.restype = wintypes.BOOL
k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]

MEM_COMMIT = 0x1000
PAGE_READABLE = {0x02, 0x04, 0x20, 0x40}  # READONLY / READWRITE / EXECUTE_READ / EXECUTE_READWRITE


class MEMORY_BASIC_INFORMATION64(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_ulonglong),
        ("AllocationBase", ctypes.c_ulonglong),
        ("AllocationProtect", wintypes.DWORD),
        ("__alignment1", wintypes.DWORD),
        ("RegionSize", ctypes.c_ulonglong),
        ("State", wintypes.DWORD),
        ("Protect", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("__alignment2", wintypes.DWORD),
    ]


class Context:
    def __init__(self, hwnd: int) -> None:
        self.hwnd = hwnd
        self.pid = window.window_pid(hwnd)
        self.kb = KeyboardController()
        self.g = Grabber(hwnd)
        self._proc = None

    # ---------- 输入 ----------
    def keys(self, keys: list[str]) -> list[str]:
        self.kb.check_safety(self.hwnd)
        self.kb.set_keys(keys)
        return list(self.kb.pressed)

    def tap(self, key: str, hold: float = 0.05) -> None:
        self.kb.check_safety(self.hwnd)
        self.kb.tap(key, hold)

    def release(self) -> None:
        self.kb.release_all()

    def focus(self) -> bool:
        return window.focus(self.hwnd)

    def foreground(self) -> bool:
        return window.is_foreground(self.hwnd)

    # ---------- 画面 ----------
    def grab(self) -> np.ndarray:
        return self.g.grab().image

    def box(self) -> window.ClientBox:
        return window.client_box(self.hwnd)

    def click(self, x: int, y: int) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        b = self.box()
        sx, sy = b.left + x, b.top + y
        sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        ax, ay = int(sx * 65535 / (sw - 1)), int(sy * 65535 / (sh - 1))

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

        pos = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pos))
        for flags in (0x8001, 0x0002, 0x0004):
            inp = INPUT(type=0)
            inp.u.mi = MOUSEINPUT(ax, ay, 0, flags, 0, None)
            user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
            time.sleep(0.025)
        user32.SetCursorPos(pos.x, pos.y)

    # ---------- 只读内存 ----------
    def open_process(self) -> bool:
        if self._proc:
            return True
        h = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_LIMITED_INFORMATION, False, self.pid)
        if not h:
            self._err = ctypes.get_last_error()
            return False
        self._proc = h
        return True

    @property
    def open_error(self) -> int:
        return getattr(self, "_err", 0)

    def close_process(self) -> None:
        if self._proc:
            k32.CloseHandle(self._proc)
            self._proc = None

    def read(self, addr: int, size: int) -> bytes | None:
        if not self.open_process():
            return None
        buf = ctypes.create_string_buffer(size)
        got = ctypes.c_size_t(0)
        ok = k32.ReadProcessMemory(self._proc, ctypes.c_void_p(addr), buf, size, ctypes.byref(got))
        if not ok or got.value != size:
            return None
        return buf.raw

    def regions(self, max_size: int | None = None):
        """枚举可读已提交内存区域：[{base,size,protect,type}]。"""
        if not self.open_process():
            return []
        out = []
        addr = 0
        mbi = MEMORY_BASIC_INFORMATION64()
        while True:
            r = k32.VirtualQueryEx(self._proc, ctypes.c_void_p(addr), ctypes.byref(mbi), ctypes.sizeof(mbi))
            if not r:
                break
            base, size, state, prot = int(mbi.BaseAddress), int(mbi.RegionSize), int(mbi.State), int(mbi.Protect)
            if state == MEM_COMMIT and (prot & 0xFF) in PAGE_READABLE and size > 0:
                if max_size is None or size <= max_size:
                    out.append({"base": base, "size": size, "protect": prot, "type": int(mbi.Type)})
            nxt = base + size
            if nxt <= addr:
                break
            addr = nxt
        return out

    def module_base(self, name: str = "GameApp.exe") -> int | None:
        if not self.open_process():
            return None
        TH32CS_SNAPMODULE = 0x00000008

        class MODULEENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("th32ModuleID", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("GlblcntUsage", wintypes.DWORD),
                ("ProccntUsage", wintypes.DWORD),
                ("modBaseAddr", ctypes.POINTER(ctypes.c_byte)),
                ("modBaseSize", wintypes.DWORD),
                ("hModule", ctypes.c_void_p),
                ("szModule", wintypes.WCHAR * 256),
                ("szExePath", wintypes.WCHAR * 260),
            ]

        snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | 0x00000010, self.pid)
        if snap in (0, -1):
            return None
        me = MODULEENTRY32W()
        me.dwSize = ctypes.sizeof(me)
        target = None
        if k32.Module32FirstW(snap, ctypes.byref(me)):
            while True:
                if me.szModule.lower() == name.lower():
                    target = ctypes.cast(me.modBaseAddr, ctypes.c_void_p).value
                    break
                if not k32.Module32NextW(snap, ctypes.byref(me)):
                    break
        k32.CloseHandle(snap)
        return target

    def key_states(self) -> dict[str, int]:
        """当前物理按键动作状态（在提权进程里读，避免 UIPI 屏蔽）。"""
        from ..controller.keyboard import poll_actions

        return poll_actions()
