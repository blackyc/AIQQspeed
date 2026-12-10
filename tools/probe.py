"""环境探针：进程 / 窗口 / 前台焦点 / 架构。只读，不发任何输入。"""
import ctypes
import sys
from ctypes import wintypes

import psutil
import win32gui
import win32process

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010


def find_target(keyword="GameApp"):
    out = []
    for p in psutil.process_iter(["pid", "name", "exe"]):
        try:
            name = p.info["name"] or ""
            if keyword.lower() in name.lower():
                out.append(p.info)
        except Exception:
            pass
    return out


def window_info(pid):
    rows = []

    def cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        _, wpid = win32process.GetWindowThreadProcessId(hwnd)
        if wpid != pid:
            return
        title = win32gui.GetWindowText(hwnd)
        cls = win32gui.GetClassName(hwnd)
        rect = win32gui.GetWindowRect(hwnd)
        client = win32gui.GetClientRect(hwnd)
        rows.append((hwnd, title, cls, rect, client))

    win32gui.EnumWindows(cb, None)
    return rows


def main():
    procs = find_target()
    if not procs:
        print("PROCESS: NOT FOUND")
        return 1
    for p in procs:
        print(f"PROCESS: pid={p['pid']} name={p['name']}")
        print(f"  exe: {p['exe']}")
        is64 = ctypes.c_bool()
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, p["pid"])
        print(f"  open_query_limited: handle={handle} err={ctypes.get_last_error()}")
        if handle:
            ok = k32.IsWow64Process(handle, ctypes.byref(is64))
            print(f"  is_wow64(32bit under 64): {bool(is64.value)} ok={bool(ok)}")
            rhandle = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_LIMITED_INFORMATION, False, p["pid"])
            print(f"  open_vm_read: handle={rhandle} err={ctypes.get_last_error()}")
            if rhandle:
                k32.CloseHandle(rhandle)
            k32.CloseHandle(handle)
        fg = win32gui.GetForegroundWindow()
        print(f"  foreground_hwnd={fg} title={win32gui.GetWindowText(fg)!r}")
        for hwnd, title, cls, rect, client in window_info(p["pid"]):
            print(f"  WINDOW hwnd={hwnd} class={cls!r} rect={rect} client={client} title={title[:60]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
