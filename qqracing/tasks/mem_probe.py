"""任务：只读内存可用性探测。"""
from __future__ import annotations


def run(ctx, **params):
    ok = ctx.open_process()
    info = {
        "pid": ctx.pid,
        "open_vm_read": bool(ok),
        "winerr": ctx.open_error if not ok else 0,
    }
    if ok:
        base = ctx.module_base("GameApp.exe")
        info["module_base"] = hex(base) if base else None
        if base:
            head = ctx.read(base, 64)
            info["head_ok"] = head is not None
            info["head_mz"] = head[:2].decode("latin1") if head else None
            info["head_hex"] = head[:32].hex() if head else None
        regions = ctx.regions()
        info["regions"] = len(regions)
        info["total_commit_mb"] = round(sum(r["size"] for r in regions) / 1048576, 1)
    return {"ok": True, "info": info}
