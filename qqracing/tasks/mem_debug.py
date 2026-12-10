"""任务：调试只读内存读取失败原因。"""
from __future__ import annotations

import ctypes
from ctypes import wintypes

k32 = ctypes.WinDLL("kernel32", use_last_error=True)


def run(ctx, **params):
    out = {"open": ctx.open_process(), "open_err": ctx.open_error}
    regs = ctx.regions()
    out["regions"] = len(regs)
    if not regs:
        return {"ok": True, "info": out}
    r = regs[0]
    out["first_region"] = {"base": hex(r["base"]), "size": r["size"], "type": hex(r["type"]), "protect": hex(r["protect"])}
    # 直接用原生 API 试读
    buf = ctypes.create_string_buffer(64)
    got = ctypes.c_size_t(0)
    h = ctx._proc
    out["handle"] = int(h) if h else None
    ok = k32.ReadProcessMemory(wintypes.HANDLE(h), ctypes.c_void_p(r["base"]), buf, 64, ctypes.byref(got))
    out["rpm_ok"] = bool(ok)
    out["rpm_err"] = ctypes.get_last_error()
    out["rpm_got"] = int(got.value)
    out["ctx_read"] = (ctx.read(r["base"], 64) or b"")[:8].hex() or "FAIL"
    # 试几个通道
    tests = []
    for rr in regs[:5]:
        b = ctx.read(rr["base"], min(4096, rr["size"]))
        tests.append({"base": hex(rr["base"]), "size": rr["size"], "ok": b is not None, "err": ctypes.get_last_error()})
    out["tests"] = tests
    return {"ok": True, "info": out}
