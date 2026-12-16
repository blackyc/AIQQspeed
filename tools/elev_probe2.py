"""管理员上下文：精确只读探测 GameApp 内存访问面。结果精简写入 data/reports/elev_probe2.json。"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "reports" / "elev_probe2.json"

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
ntdll = ctypes.WinDLL("ntdll", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400
MEM_COMMIT = 0x1000
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


class PROCESSENTRY32(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD), ("cntUsage", wt.DWORD), ("th32ProcessID", wt.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)), ("th32ModuleID", wt.DWORD),
        ("cntThreads", wt.DWORD), ("th32ParentProcessID", wt.DWORD),
        ("pcPriClassBase", ctypes.c_long), ("dwFlags", wt.DWORD),
        ("szExeFile", ctypes.c_char * 260),
    ]


class MEMORY_BASIC_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", wt.DWORD), ("RegionSize", ctypes.c_size_t),
        ("State", wt.DWORD), ("Protect", wt.DWORD), ("Type", wt.DWORD),
    ]


def enum_processes():
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    if snap == INVALID_HANDLE_VALUE:
        return []
    pe = PROCESSENTRY32()
    pe.dwSize = ctypes.sizeof(pe)
    out = []
    ok = k32.Process32First(snap, ctypes.byref(pe))
    while ok:
        out.append({"pid": pe.th32ProcessID, "ppid": pe.th32ParentProcessID,
                    "name": pe.szExeFile.decode("latin1", "replace"), "threads": pe.cntThreads})
        ok = k32.Process32Next(snap, ctypes.byref(pe))
    k32.CloseHandle(snap)
    return out


def read_mem(h, addr, n):
    buf = ctypes.create_string_buffer(n)
    got = ctypes.c_size_t(0)
    ok = k32.ReadProcessMemory(h, ctypes.c_void_p(addr), buf, n, ctypes.byref(got))
    return (buf.raw[:got.value] if ok else None), (0 if ok else ctypes.get_last_error()), got.value


def vquery(h, addr):
    info = MEMORY_BASIC_INFORMATION()
    r = k32.VirtualQueryEx(h, ctypes.c_void_p(addr), ctypes.byref(info), ctypes.sizeof(info))
    if not r:
        return None, ctypes.get_last_error()
    return {"base": info.BaseAddress or 0, "size": info.RegionSize, "state": info.State,
            "protect": info.Protect, "type": info.Type}, 0


def enum_modules_psapi(h):
    mods = (ctypes.c_void_p * 1024)()
    needed = wt.DWORD(0)
    ok = psapi.EnumProcessModulesEx(h, mods, ctypes.sizeof(mods), ctypes.byref(needed), 3)
    err = 0 if ok else ctypes.get_last_error()
    names = []
    if ok:
        cnt = min(needed.value // ctypes.sizeof(ctypes.c_void_p), 1024)
        buf = ctypes.create_unicode_buffer(520)
        for i in range(cnt):
            if psapi.GetModuleFileNameExW(h, mods[i], buf, 520):
                names.append({"base": mods[i], "path": buf.value})
    return names, err, needed.value


def main():
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "is_admin": bool(ctypes.windll.shell32.IsUserAnAdmin())}
    procs = enum_processes()
    res["proc_total"] = len(procs)
    res["ace_like"] = [p for p in procs if any(k in p["name"].lower() for k in
                      ("ace", "sguard", "tguard", "tenprotect", "tp3", "monitor", "gameapp", "speed_loader", "qqspeed"))]
    game = next((p for p in procs if p["name"].lower() == "gameapp.exe"), None)
    res["game_pid"] = game["pid"] if game else None
    if not game:
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    pid = game["pid"]
    attempts = {}
    for label, rights in (("vm_read", PROCESS_VM_READ), ("query_info", PROCESS_QUERY_INFORMATION),
                          ("q_limited", PROCESS_QUERY_LIMITED_INFORMATION),
                          ("full", PROCESS_VM_READ | PROCESS_QUERY_INFORMATION)):
        h = k32.OpenProcess(rights, False, pid)
        attempts[label] = {"ok": bool(h), "err": 0 if h else ctypes.get_last_error()}
        if h:
            k32.CloseHandle(h)
    res["open"] = attempts

    h = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)
    if not h:
        res["open_combined_err"] = ctypes.get_last_error()
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    try:
        mods, merr, mneed = enum_modules_psapi(h)
        res["psapi_modules"] = {"count": len(mods), "err": merr, "needed": mneed,
                                "head": mods[:6]}
        # PEB via NtQueryInformationProcess
        pbi = (ctypes.c_void_p * 6)()
        st = ntdll.NtQueryInformationProcess(h, 0, pbi, ctypes.sizeof(pbi), None)
        res["ntqip_status"] = hex(st & 0xFFFFFFFF)
        peb = pbi[1] if len(pbi) > 1 else 0
        res["peb"] = peb
        if peb:
            data, err, got = read_mem(h, peb, 32)
            res["peb_read"] = {"ok": data is not None, "err": err, "got": got,
                               "hex": data[:16].hex() if data else None}
        # find GameApp base via memory scan of MZ headers in executable regions
        found = []
        addr = 0
        total_regions = 0
        committed = 0
        rpm_ok = 0
        rpm_fail = {}
        samples = []
        deadline = time.time() + 20
        while time.time() < deadline:
            info, qerr = vquery(h, addr)
            if info is None:
                break
            total_regions += 1
            if info["state"] == MEM_COMMIT:
                committed += 1
            if info["state"] == MEM_COMMIT and info["size"] >= 0x1000:
                head, err, got = read_mem(h, info["base"], 64)
                if head is not None:
                    rpm_ok += 1
                    if head[:2] == b"MZ" and len(head) >= 0x40:
                        pe_off = struct.unpack_from("<I", head, 0x3C)[0]
                        mod_head, err2, got2 = read_mem(h, info["base"] + pe_off, 4)
                        if mod_head and mod_head == b"PE\0\0":
                            found.append({"base": hex(info["base"]), "size": hex(info["size"]),
                                          "type": info["type"], "protect": info["protect"]})
                else:
                    rpm_fail[err] = rpm_fail.get(err, 0) + 1
                    if len(samples) < 8:
                        samples.append({"addr": hex(info["base"]), "size": hex(info["size"]),
                                        "protect": hex(info["protect"]), "err": err})
            addr = info["base"] + info["size"]
            if addr > 0x7FFFFFFFFFFF or info["size"] == 0:
                break
        res["scan"] = {"regions": total_regions, "committed": committed, "rpm_ok": rpm_ok,
                       "rpm_fail_errors": rpm_fail, "fail_samples": samples,
                       "pe_found": found[:40], "pe_found_count": len(found)}
    finally:
        k32.CloseHandle(h)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
