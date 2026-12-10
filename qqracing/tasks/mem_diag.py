"""任务：只读内存可行性诊断。

对比"读取本机普通进程(记事本)"与"读取游戏进程"，把代码问题与保护机制区分开。
同时尝试不同权限组合，确认是驱动过滤句柄权限，还是 API 层面被拦。
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import time
from ctypes import wintypes

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.OpenProcess.restype = wintypes.HANDLE
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.ReadProcessMemory.restype = wintypes.BOOL
k32.ReadProcessMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]

RIGHTS = {
    "vm_read|query_limited": 0x0010 | 0x1000,
    "query_information": 0x0400,
    "all_0x1F0FFF": 0x1F0FFF,
    "vm_read_write_op": 0x0010 | 0x0020 | 0x0008,
}


def _try(pid: int, rights: int, addr: int, size: int = 64):
    err = ctypes.set_last_error(0)
    h = k32.OpenProcess(rights, False, pid)
    if not h:
        return {"open": False, "open_err": ctypes.get_last_error()}
    buf = ctypes.create_string_buffer(size)
    got = ctypes.c_size_t(0)
    ok = k32.ReadProcessMemory(h, ctypes.c_void_p(addr), buf, size, ctypes.byref(got))
    e = ctypes.get_last_error()
    data = buf.raw[:8].hex() if ok else None
    k32.CloseHandle(h)
    return {"open": True, "read_ok": bool(ok), "read_err": e, "got": int(got.value), "bytes": data}


def run(ctx, **params):
    # 1) 找一个普通进程做对照：启动记事本
    np_pid = None
    if params.get("spawn_notepad", True):
        p = subprocess.Popen(["notepad.exe"])
        time.sleep(1.5)
        np_pid = p.pid
    out = {"game_pid": ctx.pid, "notepad_pid": np_pid, "tests": {}}

    # 记事本：读 PE 头（ImageBase 就是 hInstance，先按 0x140000000 试不到，用主模块基址）
    if np_pid:
        for name, rights in RIGHTS.items():
            r = _try(np_pid, rights, 0x140000000)
            out["tests"][f"notepad:{name}"] = r
        # 用 Toolhelp 找记事本主模块基址再读
        snap = k32.CreateToolhelp32Snapshot(0x8 | 0x10, np_pid)
        if snap and snap != wintypes.HANDLE(-1).value:
            base = None

            class ME(ctypes.Structure):
                _fields_ = [
                    ("dwSize", wintypes.DWORD),
                    ("cnt1", wintypes.DWORD),
                    ("cnt2", wintypes.DWORD),
                    ("gcnt", wintypes.DWORD),
                    ("pcnt", wintypes.DWORD),
                    ("modBaseAddr", ctypes.c_void_p),
                    ("modBaseSize", wintypes.DWORD),
                    ("hModule", ctypes.c_void_p),
                    ("szModule", wintypes.WCHAR * 256),
                    ("szExePath", wintypes.WCHAR * 260),
                ]

            me = ME()
            me.dwSize = ctypes.sizeof(me)
            if k32.Module32FirstW(wintypes.HANDLE(snap), ctypes.byref(me)):
                base = me.modBaseAddr
                out["notepad_module"] = {"name": me.szModule, "base": hex(base or 0)}
            k32.CloseHandle(wintypes.HANDLE(snap))
        if base:
            out["tests"]["notepad:vmread@module_base"] = _try(np_pid, RIGHTS["vm_read|query_limited"], base)
            # 关掉记事本
            try:
                subprocess.run(["taskkill", "/PID", str(np_pid), "/F"], capture_output=True)
            except Exception:
                pass

    # 2) 游戏进程：多种权限 + 多个区域
    regs = [r for r in ctx.regions() if r["size"] >= 4096][:3]
    for name, rights in RIGHTS.items():
        for i, r in enumerate(regs):
            out["tests"][f"game:{name}:reg{i}"] = _try(ctx.pid, rights, r["base"])
    # 3) 游戏模块基址（修好原型后再试）
    base = ctx.module_base("GameApp.exe")
    out["game_module_base"] = hex(base) if base else None
    if base:
        for name, rights in RIGHTS.items():
            out["tests"][f"game:{name}:module_base"] = _try(ctx.pid, rights, base)
    return {"ok": True, "info": out}
