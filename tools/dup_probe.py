"""管理员上下文：尝试从同族进程复制已持有 GameApp 的句柄，绕过 Ob 回调对 VM_READ 的剥离。"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "reports" / "dup_probe.json"

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
ntdll = ctypes.WinDLL("ntdll", use_last_error=True)
PROCESS_DUP_HANDLE = 0x0040
DUPLICATE_SAME_ACCESS = 0x0002
PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400

class PROCESSENTRY32(ctypes.Structure):
    _fields_ = [("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
                ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)), ("th32ModuleID", wt.DWORD),
                ("cntThreads", wt.DWORD), ("th32ParentProcessID", wt.DWORD),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", wt.DWORD),
                ("szExeFile", ctypes.c_char * 260)]

class OBJECT_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [("Attributes", wt.ULONG), ("GrantedAccess", wt.ULONG), ("HandleCount", wt.ULONG),
                ("PointerCount", wt.ULONG), ("PagedPoolCharge", wt.ULONG), ("NonPagedPoolCharge", wt.ULONG),
                ("Reserved", wt.ULONG * 3), ("NameInfoSize", wt.ULONG), ("TypeInfoSize", wt.ULONG),
                ("SecurityDescriptorSize", wt.ULONG), ("CreationTime", ctypes.c_longlong)]


def enum_procs():
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    pe = PROCESSENTRY32(); pe.dwSize = ctypes.sizeof(pe)
    out = []
    if snap == ctypes.c_void_p(-1).value:
        return out
    ok = k32.Process32First(snap, ctypes.byref(pe))
    while ok:
        out.append((pe.th32ProcessID, pe.th32ParentProcessID, pe.szExeFile.decode("latin1", "replace")))
        ok = k32.Process32Next(snap, ctypes.byref(pe))
    k32.CloseHandle(snap)
    return out


def main():
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "candidates": []}
    procs = enum_procs()
    game = next((p for p in procs if p[2].lower() == "gameapp.exe"), None)
    if not game:
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); return
    game_pid = game[0]
    res["game_pid"] = game_pid
    # 候选：父进程、兄弟/子进程（含非 CEF）
    cand = [p for p in procs if p[0] != game_pid and (
        p[1] == game_pid or p[0] == game[1] or "monitor" in p[2].lower() or "sguard" in p[2].lower()
        or "ace" in p[2].lower() or "点" in p[2] or " laun" in p[2].lower())]
    res["cand_names"] = [(p[0], p[1], p[2]) for p in cand]
    h_src_map = {}
    for pid, ppid, name in cand:
        hs = k32.OpenProcess(PROCESS_DUP_HANDLE, False, pid)
        if not hs:
            err = ctypes.get_last_error()
            res["candidates"].append({"pid": pid, "name": name, "open_dup": False, "err": err})
            continue
        entry = {"pid": pid, "name": name, "open_dup": True, "found": []}
        # 暴力枚举句柄值
        for hv in range(4, 0x20000, 4):
            h_out = ctypes.c_void_p()
            ok = k32.DuplicateHandle(hs, ctypes.c_void_p(hv), k32.GetCurrentProcess(),
                                     ctypes.byref(h_out), 0, False, DUPLICATE_SAME_ACCESS)
            if not ok:
                continue
            try:
                qpid = k32.GetProcessId(h_out)
                if qpid == game_pid:
                    obi = OBJECT_BASIC_INFORMATION(); rl = wt.ULONG(0)
                    st = ntdll.NtQueryObject(h_out, 0, ctypes.byref(obi), ctypes.sizeof(obi), ctypes.byref(rl))
                    ga = obi.GrantedAccess
                    buf = ctypes.create_string_buffer(64); got = ctypes.c_size_t(0)
                    st_r = ntdll.NtReadVirtualMemory(h_out, ctypes.c_void_p(0x400000), buf, 64, ctypes.byref(got))
                    entry["found"].append({"src_handle": hex(hv), "granted": hex(ga),
                                           "read_status": hex(st_r & 0xFFFFFFFF), "got": got.value,
                                           "hex": buf.raw[:16].hex() if st_r == 0 else None})
            finally:
                k32.CloseHandle(h_out)
        k32.CloseHandle(hs)
        res["candidates"].append(entry)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
