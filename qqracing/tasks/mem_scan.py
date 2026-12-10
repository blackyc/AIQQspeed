"""任务：多帧差分扫描，定位随加速连续增长的 float（速度候选）。

流程（内存友好版）：
1. 低速/静止时第 1 遍：只保存"落在低值窗口内"的槽位下标与初值，不保存整块内存。
2. 按住油门 N 秒后第 2 遍：对相同槽位比较，保留落在高值窗口且增量合理的。
3. 再过 0.3s 第 3 遍：要求继续增长。
4. 只读，不写任何内存。
"""
from __future__ import annotations

import time

import numpy as np

CHUNK = 8 << 20
MEM_PRIVATE = 0x20000


def chunks(ctx, private_only: bool = True, limit_mb: int = 0):
    out = []
    for r in ctx.regions():
        if r["size"] < 4096:
            continue
        if private_only and r["type"] != MEM_PRIVATE:
            continue
        base, size = r["base"], r["size"]
        for off in range(0, size, CHUNK):
            n = min(CHUNK, size - off)
            if n < 4096:
                continue
            out.append((base + off, n))
            if limit_mb and sum(s for _, s in out) > limit_mb * 1048576:
                return out
    return out


def _read(ctx, base: int, size: int):
    buf = ctx.read(base, size)
    if buf is None:
        return None
    return np.frombuffer(buf, dtype=np.uint8)


def scan(ctx, **params):
    lo1 = float(params.get("v1_lo", -2.0))
    hi1 = float(params.get("v1_hi", 80.0))
    lo2 = float(params.get("v2_lo", 60.0))
    hi2 = float(params.get("v2_hi", 900.0))
    dlo = float(params.get("d_lo", 15.0))
    dhi = float(params.get("d_hi", 500.0))
    accel = float(params.get("accel_s", 2.0))
    key = params.get("key", "UP")
    top = int(params.get("top", 40))
    private_only = bool(params.get("private_only", True))

    chs = chunks(ctx, private_only=private_only)
    t0 = time.monotonic()
    stage1 = []
    scanned = 0
    for base, size in chs:
        raw = _read(ctx, base, size)
        if raw is None:
            continue
        n = raw.size // 4 * 4
        v = raw[:n].view(np.float32)
        scanned += v.size
        m = np.isfinite(v) & (v >= lo1) & (v <= hi1)
        idx = np.flatnonzero(m)
        if idx.size:
            stage1.append((base, idx.astype(np.int32), v[idx].copy()))
    t_read1 = time.monotonic() - t0

    ctx.keys([key])
    time.sleep(accel)

    t0 = time.monotonic()
    stage2 = []
    for base, idx, v1 in stage1:
        raw = _read(ctx, base, (int(idx[-1]) + 1) * 4)
        if raw is None:
            continue
        v2 = np.frombuffer(raw, dtype=np.float32)
        if idx[-1] >= v2.size:
            continue
        vv = v2[idx]
        d = vv - v1
        keep = np.isfinite(vv) & (vv >= lo2) & (vv <= hi2) & (d >= dlo) & (d <= dhi)
        if keep.any():
            stage2.append((base, idx[keep], v1[keep], vv[keep]))
    t_read2 = time.monotonic() - t0
    ctx.release()

    time.sleep(0.3)
    out = []
    for base, idx, v1, v2 in stage2:
        raw = _read(ctx, base, (int(idx[-1]) + 1) * 4)
        if raw is None:
            continue
        v3 = np.frombuffer(raw, dtype=np.float32)
        ok = idx < v3.size
        idx, v1, v2, v3v = idx[ok], v1[ok], v2[ok], v3[idx[ok]]
        keep = v3v > v2 + 0.5
        for a, x1, x2, x3 in zip(idx[keep], v1[keep], v2[keep], v3v[keep]):
            out.append(
                {"addr": int(base + int(a) * 4), "v1": round(float(x1), 2), "v2": round(float(x2), 2), "v3": round(float(x3), 2)}
            )

    out.sort(key=lambda e: e["v3"], reverse=True)
    return {
        "ok": True,
        "chunks": len(chs),
        "scanned_floats": scanned,
        "read_s_1": round(t_read1, 2),
        "read_s_2": round(t_read2, 2),
        "stage1": sum(len(i) for _, i, _ in stage1),
        "stage2": sum(len(i) for _, i, _, _ in stage2),
        "candidates": len(out),
        "top": out[:top],
    }


def run(ctx, **params):
    if not ctx.open_process():
        return {"ok": False, "error": f"OpenProcess 失败 err={ctx.open_error}"}
    return scan(ctx, **params)
