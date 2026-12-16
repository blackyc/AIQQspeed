"""管理员上下文下的只读环境探测：枚举游戏/ACE 进程、模块、可访问性。
仅读取，不写入游戏进程。结果写入 data/reports/elev_probe.json。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "reports" / "elev_probe.json"

k32 = ctypes.WinDLL("kernel32", use_last_error=True)

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010
TH32CS_SNAPPROCESS = 0x2
TH32CS_SNAPMODULE = 0x8
TH32CS_SNAPMODULE32 = 0x10
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
MEM_COMMIT = 0x1000


class PROCESSENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)), ("th32ModuleID", wt.DWORD),
        ("cntThreads", wt.DWORD), ("th32ParentProcessID", wt.DWORD),
        ("pcPriClassBase", ctypes.c_long), ("dwFlags", wt.DWORD),
        ("szExeFile", ctypes.c_char * 260),
    ]


class MODULEENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD), ("th32ModuleID", wt.DWORD), ("th32ProcessID", wt.DWORD),
        ("GlblcntUsage", wt.DWORD), ("ProccntUsage", wt.DWORD),
        ("modBaseAddr", ctypes.c_void_p), ("modBaseSize", wt.DWORD),
        ("hModule", ctypes.c_void_p), ("szModule", ctypes.c_char * 256),
        ("szExePath", ctypes.c_char * 260),
    ]


class MEMORY_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", wt.DWORD), ("RegionSize", ctypes.c_size_t),
        ("State", wt.DWORD), ("Protect", wt.DWORD), ("Type", wt.DWORD),
    ]


def enum_processes():
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == INVALID_HANDLE_VALUE:
        return []
    pe = PROCESSENTRY32()
    pe.dwSize = ctypes.sizeof(pe)
    out = []
    ok = k32.Process32First(snap, ctypes.byref(pe))
    while ok:
        out.append({"pid": pe.th32ProcessID, "ppid": pe.th32ParentProcessID,
                    "name": pe.szExeFile.decode("latin1", "replace"),
                    "threads": pe.cntThreads, "prio": pe.pcPriClassBase})
        ok = k32.Process32Next(snap, ctypes.byref(pe))
    k32.CloseHandle(snap)
    return out


def query_image(pid):
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return None
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(1024)
        if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return buf.value
        return None
    finally:
        k32.CloseHandle(h)


def enum_modules(pid):
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid)
    if snap == INVALID_HANDLE_VALUE:
        return []
    me = MODULEENTRY32()
    me.dwSize = ctypes.sizeof(me)
    out = []
    ok = k32.Module32First(snap, ctypes.byref(me))
    while ok:
        out.append({"name": me.szModule.decode("latin1", "replace"),
                    "path": me.szExePath.decode("latin1", "replace"),
                    "base": me.modBaseAddr or 0, "size": me.modBaseSize})
        ok = k32.Module32Next(snap, ctypes.byref(me))
    k32.CloseHandle(snap)
    return out


def read_mem(h, addr, n):
    buf = ctypes.create_string_buffer(n)
    got = ctypes.c_size_t(0)
    ok = k32.ReadProcessMemory(h, ctypes.c_void_p(addr), buf, n, ctypes.byref(got))
    if not ok:
        return None, ctypes.get_last_error()
    return buf.raw[:got.value], 0


def regions(h, limit=4000):
    info = MEMORY_BASIC_INFORMATION()
    addr = 0
    out = []
    while len(out) < limit:
        r = k32.VirtualQueryEx(h, ctypes.c_void_p(addr), ctypes.byref(info), ctypes.sizeof(info))
        if not r:
            break
        if info.State == MEM_COMMIT and info.Protect != 0:
            out.append({"base": info.BaseAddress or 0, "size": info.RegionSize,
                        "protect": info.Protect, "type": info.Type})
        addr = (info.BaseAddress or 0) + info.RegionSize
        if addr > 0x7FFFFFFFFFFF:
            break
    return out


def probe_process(p):
    pid = p["pid"]
    image = query_image(pid)
    rec = {"pid": pid, "name": p["name"], "image": image}
    acc = {}
    for label, rights in (("query", PROCESS_QUERY_LIMITED_INFORMATION), ("vm_read", PROCESS_VM_READ)):
        h = k32.OpenProcess(rights, False, pid)
        acc[label] = {"ok": bool(h), "err": 0 if h else ctypes.get_last_error()}
        if h:
            k32.CloseHandle(h)
    rec["access"] = acc
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if h:
        rec["modules"] = enum_modules(pid)
        regs = regions(h)
        rec["region_count"] = len(regs)
        rec["regions"] = regs[:60]
        mods = [m for m in rec["modules"] if m["name"].lower() in ("gameapp.exe", "qqspeed_loader.exe", "qqspeed_launcher.exe")]
        if mods:
            head, err = read_mem(h, mods[0]["base"], 64)
            rec["head_read"] = {"ok": head is not None, "err": err, "hex": head.hex() if head else None}
        k32.CloseHandle(h)
    else:
        rec["open_combined_err"] = ctypes.get_last_error()
    return rec


def main():
    t0 = time.time()
    procs = enum_processes()
    result = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "is_admin": bool(ctypes.windll.shell32.IsUserAnAdmin()),
              "process_count": len(procs), "processes": [], "interesting": []}
    keywords = ("qqspeed", "gameapp", "ace", "sguard", "tguard", "tenprotect", "tp3", "qq飞车")
    for p in procs:
        image = query_image(p["pid"])
        entry = {**p, "image": image}
        low = (p["name"] + " " + (image or "")).lower()
        if any(k in low for k in keywords):
            result["interesting"].append(entry)
        result["processes"].append(entry)
    result["probes"] = []
    seen = set()
    for e in result["interesting"]:
        if e["pid"] in seen or e["pid"] in (0, 4):
            continue
        seen.add(e["pid"])
        try:
            result["probes"].append(probe_process(e))
        except Exception as ex:
            result["probes"].append({"pid": e["pid"], "name": e["name"], "error": repr(ex)})
    result["elapsed"] = round(time.time() - t0, 2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"WROTE {OUT} admin={result['is_admin']} procs={len(procs)} interesting={len(result['interesting'])}")


if __name__ == "__main__":
    main()
