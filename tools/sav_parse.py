"""只读解析 QQ飞车单机版影子挑战/录像 .sav 文件（离线，不碰进程内存）。

布局（已用相邻槽位差分验证）：
  - 固定槽位数组，槽大小 230 或 218 字节。
  - 槽内字段偏移（相对槽首）：
        +48 sin? +52 sin? +56 cos
        +60 x, +64 y, +68 z   (float32, 世界坐标)
        +72 vx, +76 vy        (float32)
        +108 时间戳 (u32 毫秒) —— 大多数文件
        +16  时间戳 (u32 毫秒) —— putong_high 等个别文件
  - 文件开头有 base 字节头（不同文件不同），之后是连续槽位。

用法：
    python tools/sav_parse.py <file.sav> [--json out.json] [--dump-frames out.jsonl]
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

STRIDES = (230, 218)
TIME_OFFSETS = (108, 88, 80, 16, 24, 20)
COORD_OFFSETS = (60, 64, 68)
VEL_OFFSETS = (72, 76)


def _f32(b, o):
    return struct.unpack_from("<f", b, o)[0]


def _u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def _plausible_xyz(b, o):
    try:
        vals = struct.unpack_from("<3f", b, o)
    except struct.error:
        return False
    return all(math.isfinite(v) and abs(v) < 1e5 for v in vals)


def detect_time_offset(data: bytes, stride: int, base: int, n_slots: int) -> int:
    """选一个相邻槽位增量落在 (0, 120ms] 占比最高的 u32 字段。"""
    best = (0.0, TIME_OFFSETS[0])
    for a in TIME_OFFSETS:
        hits = 0
        tot = 0
        for k in range(50, min(n_slots - 1, 4000), 5):
            try:
                t1 = _u32(data, base + k * stride + a)
                t2 = _u32(data, base + (k + 1) * stride + a)
            except struct.error:
                continue
            tot += 1
            if 0 < t2 - t1 <= 120:
                hits += 1
        if tot and hits / tot > best[0]:
            best = (hits / tot, a)
    return best[1]


def detect_base(data: bytes, stride: int, time_off: int) -> tuple[int, float]:
    """在 0..stride 内找使时间字段最连续的对齐偏移。"""
    best = (0, 0.0)
    for base in range(stride):
        n = (len(data) - base) // stride
        if n < 100:
            continue
        hits = 0
        tot = 0
        for k in range(50, min(n - 1, 1500), 3):
            try:
                t1 = _u32(data, base + k * stride + time_off)
                t2 = _u32(data, base + (k + 1) * stride + time_off)
            except struct.error:
                continue
            tot += 1
            if 0 < t2 - t1 <= 120:
                hits += 1
        score = hits / tot if tot else 0.0
        if score > best[1]:
            best = (base, score)
    return best


def parse_layout(data: bytes):
    """返回 (stride, base, time_off, valid_start, valid_end)。"""
    n_total = len(data)
    best = None
    for stride in STRIDES:
        for time_off in TIME_OFFSETS:
            for base in range(stride):
                n = (n_total - base) // stride
                if n < 300:
                    continue
                # 综合评分：时间连续 + 坐标在动
                hits = 0
                moving = 0
                tot = 0
                prev = None
                for k in range(400, min(n - 1, 3000), 5):
                    o = base + k * stride
                    try:
                        t = _u32(data, o + time_off)
                        ok_xyz = _plausible_xyz(data, o + 60)
                    except struct.error:
                        continue
                    if not ok_xyz:
                        prev = None
                        continue
                    x, y, z = struct.unpack_from("<3f", data, o + 60)
                    if prev is not None:
                        pt, px, py = prev
                        d = math.hypot(x - px, y - py)
                        if 0 < t - pt <= 120:
                            hits += 1
                            if 0.0005 < d < 30:
                                moving += 1
                        tot += 1
                    prev = (t, x, y)
                if tot < 50:
                    continue
                score = (hits / tot) * (0.2 + moving / tot)
                if best is None or score > best[0]:
                    best = (score, stride, base, time_off)
                if score >= 0.95:
                    break
            if best and best[0] >= 0.95:
                break
        if best and best[0] >= 0.95:
            break
    if best is None:
        raise RuntimeError("无法识别 sav 布局")
    _, stride, base, time_off = best

    # 找最长的有效连续段：时间单调、坐标合理
    n = (n_total - base) // stride
    runs = []
    s = None
    prev_t = None
    for k in range(n):
        o = base + k * stride
        ok = False
        try:
            t = _u32(data, o + time_off)
            x, y, z = struct.unpack_from("<3f", data, o + 60)
            if _plausible_xyz(data, o + 60) and 0 <= t:
                if prev_t is None or 0 <= t - prev_t <= 200:
                    ok = True
                prev_t = t
        except struct.error:
            pass
        if ok:
            if s is None:
                s = k
        else:
            if s is not None and k - s >= 20:
                runs.append((s, k - 1))
            s = None
            prev_t = None
    if s is not None and n - s >= 20:
        runs.append((s, n - 1))
    if not runs:
        raise RuntimeError("未找到有效帧段")
    start, end = max(runs, key=lambda r: r[1] - r[0])
    return stride, base, time_off, start, end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sav")
    ap.add_argument("--json", default="")
    ap.add_argument("--dump-frames", default="")
    ap.add_argument("--stride", type=int, default=0)
    ap.add_argument("--base", type=int, default=-1)
    ap.add_argument("--time-offset", type=int, default=-1)
    args = ap.parse_args()

    data = Path(args.sav).read_bytes()
    if args.stride and args.base >= 0 and args.time_offset >= 0:
        # 显式布局：直接定有效段
        stride, base, time_off = args.stride, args.base, args.time_offset
        n = (len(data) - base) // stride
        runs = []
        s = None
        prev_t = None
        for k in range(n):
            o = base + k * stride
            ok = False
            try:
                t = _u32(data, o + time_off)
                if _plausible_xyz(data, o + 60) and 0 <= t:
                    if prev_t is None or 0 <= t - prev_t <= 200:
                        ok = True
                    prev_t = t
            except struct.error:
                pass
            if ok:
                if s is None:
                    s = k
            else:
                if s is not None and k - s >= 20:
                    runs.append((s, k - 1))
                s = None
                prev_t = None
        if s is not None and n - s >= 20:
            runs.append((s, n - 1))
        if not runs:
            raise RuntimeError("未找到有效帧段")
        start, end = max(runs, key=lambda r: r[1] - r[0])
    else:
        stride, base, time_off, start, end = parse_layout(data)
    recs = []
    for k in range(start, end + 1):
        o = base + k * stride
        x, y, z = struct.unpack_from("<3f", data, o + 60)
        vx, vy = struct.unpack_from("<2f", data, o + 72)
        if not (math.isfinite(vx) and abs(vx) < 1e4):
            vx, vy = struct.unpack_from("<2f", data, o + 76)
        if not (math.isfinite(vx) and abs(vx) < 1e4):
            # 速度偏移不可靠时用位置差分估计
            if k > start:
                po = base + (k - 1) * stride
                px, py = struct.unpack_from("<2f", data, po + 60)
                dt = (_u32(data, o + time_off) - _u32(data, po + time_off)) / 1000.0
                if dt > 0:
                    vx, vy = (x - px) / dt, (y - py) / dt
                else:
                    vx = vy = None
            else:
                vx = vy = None
        if vx is not None and not (math.isfinite(vx) and abs(vx) < 1e4):
            vx, vy = None, None
        if vy is not None and not (math.isfinite(vy) and abs(vy) < 1e4):
            vy = None
        recs.append({
            "k": k,
            "ts": _u32(data, o + time_off),
            "x": round(x, 4), "y": round(y, 4), "z": round(z, 4),
            "vx": round(vx, 4) if vx is not None else None,
            "vy": round(vy, 4) if vy is not None else None,
            "sin": round(_f32(data, o + 52), 5),
            "cos": round(_f32(data, o + 56), 5),
        })

    pts = [(r["x"], r["y"], r["z"]) for r in recs]
    dts = [b["ts"] - a["ts"] for a, b in zip(recs, recs[1:])]
    steps = [math.dist(pts[i][:2], pts[i + 1][:2]) for i in range(len(pts) - 1)]
    dts_sorted = sorted(dts)
    summary = {
        "file": args.sav,
        "size": len(data),
        "layout": {"stride": stride, "base": base, "time_offset": time_off},
        "slot_range": [start, end],
        "frames": len(recs),
        "duration_s": round((recs[-1]["ts"] - recs[0]["ts"]) / 1000.0, 3),
        "first": recs[0],
        "last": recs[-1],
        "path_length": round(sum(steps), 2),
        "max_step": round(max(steps), 3) if steps else 0,
        "dt_median_ms": dts_sorted[len(dts_sorted) // 2] if dts_sorted else 0,
        "dt_min_ms": min(dts) if dts else None,
        "dt_max_ms": max(dts) if dts else None,
        "bbox": {
            "x": [round(min(p[0] for p in pts), 2), round(max(p[0] for p in pts), 2)],
            "y": [round(min(p[1] for p in pts), 2), round(max(p[1] for p in pts), 2)],
            "z": [round(min(p[2] for p in pts), 2), round(max(p[2] for p in pts), 2)],
        },
    }
    if args.json:
        Path(args.json).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.dump_frames:
        with open(args.dump_frames, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("first", "last")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
