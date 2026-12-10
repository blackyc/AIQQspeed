"""任务：判定 ACE 保护的具体形式，并试探几条只读通路。

1) 纯 PROCESS_VM_READ 单独打开
2) NtReadVirtualMemory（绕过 kernel32 封装）
3) DuplicateHandle 申请 VM_READ -> 判断句柄权限是否被内核剥离
4) DebugActiveProcess（调试器路径，走 debug object 而非句柄权限）
5) 是否存在 SGuard / ACE 用户态组件
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
ntdll = ctypes.WinDLL("ntdll")

k32.OpenProcess.restype = wintypes.HANDLE
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.ReadProcessMemory.restype = wintypes.BOOL
k32.ReadProcessMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
k32.DebugActiveProcess.restype = wintypes.BOOL
k32.DebugActiveProcess.argtypes = [wintypes.DWORD]
k32.DebugActiveProcessStop.restype = wintypes.BOOL
k32.DebugActiveProcessStop.argtypes = [wintypes.DWORD]
k32.DuplicateHandle.restype = wintypes.BOOL
k32.DuplicateHandle.argtypes = [
    wintypes.HANDLE,
    wintypes.HANDLE,
    wintypes.HANDLE,
    ctypes.POINTER(wintypes.HANDLE),
    wintypes.DWORD,
    wintypes.BOOL,
    wintypes.DWORD,
]
ntdll.NtReadVirtualMemory.restype = ctypes.c_long
ntdll.NtReadVirtualMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]

PROCESS_VM_READ = 0x0010
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _proc_list():
    import subprocess

    try:
        out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=8).stdout
    except Exception:
        return []
    rows = []
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) >= 2 and any(k in parts[0].lower() for k in ("sguard", "ace", "ten", "tao", "qqspeed")):
            rows.append(parts[:2])
    return rows


def run(ctx, **params):
    info = {"pid": ctx.pid, "suspicious_processes": _proc_list()}
    regs = [r for r in ctx.regions() if r["size"] >= 4096]
    if not regs:
        return {"ok": False, "error": "拿不到可读区域", "info": info}
    addr = regs[0]["base"]
    size = 64

    def read_with(handle):
        buf = ctypes.create_string_buffer(size)
        got = ctypes.c_size_t(0)
        ok = k32.ReadProcessMemory(handle, ctypes.c_void_p(addr), buf, size, ctypes.byref(got))
        return bool(ok), ctypes.get_last_error(), buf.raw[:8].hex()

    # 1) 纯 VM_READ
    ctypes.set_last_error(0)
    h1 = k32.OpenProcess(PROCESS_VM_READ, False, ctx.pid)
    info["open_pure_vm_read"] = {"handle": bool(h1), "err": ctypes.get_last_error()}
    if h1:
        ok, err, data = read_with(h1)
        info["rpm_pure_vm_read"] = {"ok": ok, "err": err, "bytes": data}
        # 3) 复制句柄要 VM_READ
        dup = wintypes.HANDLE()
        cur = k32.GetCurrentProcess()
        okd = k32.DuplicateHandle(wintypes.HANDLE(h1), wintypes.HANDLE(h1), wintypes.HANDLE(cur), ctypes.byref(dup), PROCESS_VM_READ, False, 0)
        info["duplicate_want_vm_read"] = {"ok": bool(okd), "err": ctypes.get_last_error()}
        if okd:
            k32.CloseHandle(dup)
        # 2) NtReadVirtualMemory
        buf = ctypes.create_string_buffer(size)
        got = ctypes.c_size_t(0)
        st = ntdll.NtReadVirtualMemory(wintypes.HANDLE(h1), ctypes.c_void_p(addr), buf, size, ctypes.byref(got))
        info["nt_read_virtual_memory"] = {"status": int(st) & 0xFFFFFFFF, "status_hex": hex(int(st) & 0xFFFFFFFF), "got": int(got.value)}
        k32.CloseHandle(wintypes.HANDLE(h1))

    # 4) 调试器路径
    ctypes.set_last_error(0)
    ok = k32.DebugActiveProcess(ctx.pid)
    info["debug_active_process"] = {"ok": bool(ok), "err": ctypes.get_last_error()}
    if ok:
        h2 = k32.OpenProcess(PROCESS_VM_READ, False, ctx.pid)
        if h2:
            okr, errr, data = read_with(h2)
            info["rpm_while_debugging"] = {"ok": okr, "err": errr, "bytes": data}
            k32.CloseHandle(wintypes.HANDLE(h2))
        k32.DebugActiveProcessStop(ctx.pid)
    return {"ok": True, "info": info}
