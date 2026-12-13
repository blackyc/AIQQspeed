"""QQ飞车 .sav 录像格式探测。

已知：未压缩定长结构体序列，周期 460 字节，全文件约 1400 条。
本脚本做三件事：
  1. 解析头部（GBK 元数据）
  2. 找到记录起点，切出 (n, 460) 矩阵
  3. 报告可疑字段：0/1 字节（按键位）、平滑 float（坐标/角度）、以及和人工按键日志的相关性

    python -m tools.sav_probe --sav "C:/Users/tabe/Documents/QQ飞车/录像文件/老街管道-20261213-021648-U10105.sav"
    python -m tools.sav_probe --sav ... --demo data/demos/demo5_021640/demo.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

REC = 460  # 由自相似度扫出的记录周期


def parse_header(b: bytes, limit: int = 512) -> list[str]:
    """头部是一串 GBK 文本，直接按可读字符切出来即可。"""
    txt = b[:limit].decode("gbk", errors="ignore")
    return [t for t in re.split(r"[\x00-\x1f]+", txt) if len(t.strip()) >= 3][:10]


def find_start(b: bytes, rec: int = REC, lo: int = 0, hi: int = 4096) -> tuple[int, float]:
    """在头部之后寻找记录边界：使 rec 周期性最强的起点。"""
    arr = np.frombuffer(b, dtype=np.uint8)
    best, best_s = lo, 0.0
    seg_len = 30000
    hi = min(hi, len(arr) - seg_len - rec * 8)
    for off in range(lo, max(lo + 1, hi)):
        seg = arr[off:off + seg_len]
        s = float((seg[:-rec] == seg[rec:]).mean())
        if s > best_s:
            best, best_s = off, s
    return best, best_s


def describe(rec: np.ndarray) -> dict:
    n, P = rec.shape
    f32 = rec.view(np.float32)
    uniq = [len(np.unique(rec[:, i])) for i in range(P)]

    bits = []
    for i in range(P):
        if uniq[i] <= 2:
            col = rec[:, i]
            flips = int((col[1:] != col[:-1]).sum())
            if 2 <= flips <= n * 0.5:      # 会变化的布尔才有意义
                bits.append((i, round(flips / n, 3), int(col.mean() > 0)))

    smooth = []
    for j in range(P // 4):
        col = f32[:, j].astype(np.float64)
        if not np.all(np.isfinite(col)):
            continue
        d = np.abs(np.diff(col))
        span = float(np.nanmax(col) - np.nanmin(col))
        if span < 1e-3 or span > 1e6:
            continue
        md = float(np.nanmedian(d))
        if md < span * 0.05:               # 平滑（不是随机噪声）
            smooth.append((j * 4, round(span, 2), round(md, 4)))
    smooth.sort(key=lambda t: -t[1])
    return {"bits": bits, "floats": smooth}


def corr_with_keys(rec: np.ndarray, jsonl: Path) -> list[tuple]:
    """把每条记录当作候选位，与人工按键序列做互相关，找最像"按键位"的字节。"""
    rows = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("rs", 0) > 0.8]
    if len(rows) < 50:
        return []
    n = rec.shape[0]
    keys = {k: np.array([r.get(k, 0) for r in rows], float) for k in ("accel", "left", "right", "drift")}
    # 重采样按键序列到记录数
    idx = np.linspace(0, len(rows) - 1, n).astype(int)
    keys = {k: v[idx] for k, v in keys.items()}

    hits = []
    for i in range(rec.shape[1]):
        col = rec[:, i]
        if len(np.unique(col)) > 2:
            continue
        best = (0.0, "")
        for name, v in keys.items():
            if v.std() < 1e-6:
                continue
            c = float(np.corrcoef(col.astype(float), v)[0, 1])
            if abs(c) > abs(best[0]):
                best = (c, name)
        if abs(best[0]) > 0.5:
            hits.append((i, round(best[0], 3), best[1]))
    hits.sort(key=lambda t: -abs(t[1]))
    return hits[:10]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sav", default=None, help="留空则用 --dir 目录里最新的一个")
    ap.add_argument("--dir", default=str(Path.home() / "Documents" / "QQ飞车" / "录像文件"))
    ap.add_argument("--pick", type=int, default=0, help="0=最新")
    ap.add_argument("--demo", default=None)
    a = ap.parse_args()

    target = Path(a.sav) if a.sav else sorted(
        Path(a.dir).glob("*.sav"), key=lambda p: p.stat().st_mtime)[::-1][a.pick]
    a.sav = target
    b = Path(a.sav).read_bytes()
    print(f"文件 {Path(a.sav).name} | {len(b)} 字节 | 周期 {REC} -> {len(b)/REC:.1f} 条")
    print("头部字段:", parse_header(b))

    start, score = find_start(b)
    n = (len(b) - start) // REC
    rec = np.frombuffer(b[start:start + n * REC], np.uint8).reshape(n, REC)
    print(f"记录起点 {start}（周期自相似度 {score:.3f}）| 记录 {n} 条")

    d = describe(rec)
    print(f"\n疑似按键位（0/1 且会翻转）{len(d['bits'])} 个：")
    for i, flips, mean in d["bits"][:16]:
        print(f"  off {i:3d}  翻转率 {flips:.2f}  均值为1比例 {mean}")
    print(f"\n平滑数值字段（疑似坐标/角度/速度）{len(d['floats'])} 个，按跨度排序前 12：")
    for off, span, md in d["floats"][:12]:
        print(f"  off {off:3d}  跨度 {span:>10.2f}  中位变化 {md:.4f}")

    if a.demo:
        print("\n与人工按键日志的相关性 Top10（|r|>0.5）：")
        for i, c, name in corr_with_keys(rec, Path(a.demo)):
            print(f"  off {i:3d}  r={c:+.3f}  <- {name}")
        print("（若某字节与 left/right/drift 高相关，基本可确认是按键位）")


if __name__ == "__main__":
    main()
