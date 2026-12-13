"""清洗从录像面板提取的按键序列：补漏检、去抖动。

已知问题：面板高亮会闪，导致某些帧读成"松开"。实测参考录像里 ↑ 中间断了 8.3 秒，
而同期速度还在上升——必然是漏检。

规则：
  1. 短断档（<= flicker_ms）一律视为"仍按住"
  2. 油门：长断档如果同期速度仍然很高（>= fast_v），也判为漏检补上
  3. 输出新文件，不改原文件

用法：
  python -m tools.clean_keys --keys data/demos/kb_xxx/keys.jsonl \
      --sync data/demos/ref_30s970/sync.jsonl --out data/demos/kb_xxx/keys_clean.jsonl
"""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def speed_at(sync: list[dict], s_t: list[float], t: float) -> float | None:
    if not sync:
        return None
    i = bisect.bisect_right(s_t, t) - 1
    return sync[max(0, i)].get("spd")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", required=True)
    ap.add_argument("--sync", default=None, help="带 spd 的同步数据，用于判断油门是否漏检")
    ap.add_argument("--out", required=True)
    ap.add_argument("--flicker-ms", type=float, default=120.0)
    ap.add_argument("--fast-v", type=float, default=60.0, help="断档期间速度高于此值就认为油门漏检")
    a = ap.parse_args()

    rows = load(Path(a.keys))
    sync = load(Path(a.sync)) if a.sync else []
    s_t = [r["t"] for r in sync]

    names = sorted({k for r in rows for k in r["keys"]})
    print(f"{len(rows)} 帧，出现过的键: {names}")

    # 统一成 逐帧 bool 表
    flags = {k: [k in r["keys"] for r in rows] for k in names}
    ts = [r["t"] for r in rows]

    def fill_gaps(name: str, max_ms: float, cond=None) -> int:
        seq = flags[name]
        fixed = 0
        i = 0
        n = len(seq)
        while i < n:
            if seq[i]:
                i += 1
                continue
            j = i
            while j < n and not seq[j]:
                j += 1
            dur = (ts[j] - ts[i]) * 1000 if j < n else 0.0
            ok = 0 < j < n and dur <= max_ms
            if not ok and cond is not None and 0 < j < n:
                ok = cond(ts[i], ts[j])
            if ok:
                for k in range(i, j):
                    seq[k] = True
                fixed += 1
            i = j
        return fixed

    # 1) 所有键：短闪烁补上
    for k in names:
        n1 = fill_gaps(k, a.flicker_ms)
        if n1:
            print(f"  {k}: 补短断档 {n1} 处")

    # 2) 油门：长断档但速度仍然很高 -> 漏检
    if sync and "UP" in flags:
        def fast(start: float, end: float) -> bool:
            v0 = speed_at(sync, s_t, start)
            v1 = speed_at(sync, s_t, end)
            return v0 is not None and v1 is not None and min(v0, v1) >= a.fast_v

        n2 = fill_gaps("UP", 60_000, cond=fast)
        if n2:
            print(f"  UP: 按速度判据补长断档 {n2} 处")

    # 输出
    out_rows = []
    for i, r in enumerate(rows):
        keys = [k for k in names if flags[k][i]]
        out_rows.append({"t": r["t"], "keys": keys})
    Path(a.out).write_text("\n".join(json.dumps(r) for r in out_rows) + "\n", encoding="utf-8")

    duty = {k: round(sum(flags[k]) / len(rows), 3) for k in names}
    print("清洗后占空比:", duty)
    print(f"写入 {a.out}")


if __name__ == "__main__":
    main()
