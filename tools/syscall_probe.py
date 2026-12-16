"""管理员上下文：验证 ACE 是否在 SSDT/kernel 层过滤内存读，以及句柄授权。"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "reports" / "syscall_probe.json"

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
ntdll = ctypes.WinDLL("ntdll", use_last_error=True)

# SC_SYSINFO syscall numbers for Windows 10 19045 x64
SYS_NT_READVIRTUALMEMORY = 0x3F
SYS_NT_QUERYVIRTUALMEMORY = 0x23


def get_game_pid():
    import subprocess
    out = subprocess.check_output(["tasklist", "/FI", "IMAGENAME eq GameApp.exe", "/FO", "CSV", "/NH"]).decode("gbk", "replace")
    for line in out.splitlines():
        if "GameApp.exe" in line:
            parts = [p.strip('"') for p in line.split(",")]
            return int(parts[1])
    return None


def build_syscall_stub(ssn: int) -> ctypes.c_void_p:
    # mov r10, rcx ; mov eax, ssn ; syscall ; ret
    code = bytes([0x4C, 0x8B, 0xD1, 0xB8]) + ssn.to_bytes(4, "little") + bytes([0x0F, 0x05, 0xC3])
    buf = ctypes.create_string_buffer(code, len(code))
    k32.VirtualAlloc.restype = ctypes.c_void_p
    addr = k32.VirtualAlloc(None, len(code), 0x3000, 0x40)
    ctypes.memmove(addr, buf, len(code))
    return addr


def main():
    res = {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "is_admin": bool(ctypes.windll.shell32.IsUserAnAdmin())}
    pid = get_game_pid()
    res["game_pid"] = pid
    if not pid:
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    h = k32.OpenProcess(0x0010 | 0x0400, False, pid)
    res["open"] = {"handle": h, "err": ctypes.get_last_error() if not h else 0}
    if not h:
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    try:
        # 1) 查询句柄 GrantedAccess via NtQueryObject(ObjectBasicInformation=0)
        class OBJECT_BASIC_INFORMATION(ctypes.Structure):
            _fields_ = [("Attributes", wt.ULONG), ("GrantedAccess", wt.ULONG),
                        ("HandleCount", wt.ULONG), ("PointerCount", wt.ULONG),
                        ("PagedPoolCharge", wt.ULONG), ("NonPagedPoolCharge", wt.ULONG),
                        ("Reserved", wt.ULONG * 3), ("NameInfoSize", wt.ULONG),
                        ("TypeInfoSize", wt.ULONG), ("SecurityDescriptorSize", wt.ULONG),
                        ("CreationTime", ctypes.c_longlong)]
        obi = OBJECT_BASIC_INFORMATION()
        retlen = wt.ULONG(0)
        st = ntdll.NtQueryObject(ctypes.c_void_p(h), 0, ctypes.byref(obi), ctypes.sizeof(obi), ctypes.byref(retlen))
        res["granted_access"] = {"status": hex(st & 0xFFFFFFFF), "granted": hex(obi.GrantedAccess),
                                 "handle_count": obi.HandleCount}

        # 2) 直接 syscall NtReadVirtualMemory
        stub = build_syscall_stub(SYS_NT_READVIRTUALMEMORY)
        proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
        fn = proto(stub)
        buf = ctypes.create_string_buffer(64)
        got = ctypes.c_size_t(0)
        base = 0x400000  # 常规 exe 映像基址尝试
        st2 = fn(h, ctypes.c_void_p(base), buf, 64, ctypes.byref(got)) & 0xFFFFFFFF
        res["syscall_rpm"] = {"base": hex(base), "status": hex(st2), "got": got.value,
                              "hex": buf.raw[:16].hex() if st2 == 0 else None}

        # 3) 直接 syscall NtQueryVirtualMemory (MemoryBasicInformation=0)
        # 用 ntdll 的 NtQueryVirtualMemory 对比
        class MBI(ctypes.Structure):
            _fields_ = [("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p),
                        ("AllocationProtect", wt.DWORD), ("RegionSize", ctypes.c_size_t),
                        ("State", wt.DWORD), ("Protect", wt.DWORD), ("Type", wt.DWORD)]
        mbi = MBI()
        retlen2 = ctypes.c_size_t(0)
        st3 = ntdll.NtQueryVirtualMemory(ctypes.c_void_p(h), ctypes.c_void_p(base), 0,
                                         ctypes.byref(mbi), ctypes.sizeof(mbi), ctypes.byref(retlen2))
        res["nt_qvm"] = {"status": hex(st3 & 0xFFFFFFFF), "base": hex(mbi.BaseAddress or 0),
                         "size": hex(mbi.RegionSize), "protect": hex(mbi.Protect), "state": mbi.State}

        # 4) 直接 syscall NtQueryVirtualMemory 编号 0x23：r10=ProcessHandle, rdx=BaseAddress, r8=InfoClass, r9=Buffer, [rsp+0x28]=Length, [rsp+0x30]=ReturnLength
        # 写一个专用 stub: mov r10, rcx; mov eax, 0x23; syscall; ret  (第 5/6 参数栈上直接传)
        stub2 = build_syscall_stub(SYS_NT_QUERYVIRTUALMEMORY)
        proto2 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                    ctypes.c_void_p)
        fn2 = proto2(stub2)
        mbi2 = MBI()
        retlen3 = ctypes.c_size_t(0)
        st4 = fn2(h, ctypes.c_void_p(base), 0, ctypes.byref(mbi2), ctypes.sizeof(mbi2),
                  ctypes.byref(retlen3)) & 0xFFFFFFFF
        res["syscall_qvm"] = {"status": hex(st4), "base": hex(mbi2.BaseAddress or 0),
                              "size": hex(mbi2.RegionSize), "protect": hex(mbi2.Protect),
                              "state": mbi2.State}

        # 5) 复制句柄到当前进程（同进程无意义）；测试 OpenProcess 最低权限后 DuplicateHandle
        # 6) 试探 NtWow64ReadVirtualMemory64 / NtReadVirtualMemory via 其它句柄: 例如 OpenProcess(PROCESS_ALL_ACCESS)
        h2 = k32.OpenProcess(0x1F0FFF, False, pid)
        if h2:
            got2 = ctypes.c_size_t(0)
            buf2 = ctypes.create_string_buffer(64)
            st5 = ntdll.NtReadVirtualMemory(ctypes.c_void_p(h2), ctypes.c_void_p(base), buf2, 64, ctypes.byref(got2))
            res["all_access_handle"] = {"ok": True, "status": hex(st5 & 0xFFFFFFFF), "got": got2.value,
                                        "hex": buf2.raw[:16].hex() if st5 == 0 else None}
            k32.CloseHandle(h2)
        else:
            res["all_access_handle"] = {"ok": False, "err": ctypes.get_last_error()}
    finally:
        k32.CloseHandle(h)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
