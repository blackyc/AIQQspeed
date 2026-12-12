"""离线分析人工演示的时序质量与动作粒度（不需要游戏）。

产出回答三个问题：
1. 20Hz 采样的时间抖动有多大？帧文件名里的时间戳和 t 是否一致？
2. 每个动作的"按住时长"分布如何？有多少次操作短于 1 个采样周期（=无法复现）？
3. 有没有非法组合（左右同按、油门+刹车同按）？

用法：
    python -m tools.analyze_demo                     # 分析全部 demo
    python -m tools.analyze_demo --demos demo5_021640 demo6_021814
    python -m tools.analyze_demo --out docs/demo_timing_analysis.md
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMOS = ROOT / "data" / "demos"
ACTIONS = ["accel", "nitro", "brake", "left", "right", "drift", "item"]
FNAME_TS = re.compile(r"_(\d+\.\d+)\.jpg$")


def load(demo: Path) -> list[dict]:
    p = demo / "demo.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    rows.sort(key=lambda r: r.get("t", 0.0))
    return rows


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def holds(seq: list[int]) -> list[int]:
    """把 0/1 序列压成每段"1"的长度（单位：采样点）。"""
    out, run = [], 0
    for v in seq:
        if v:
            run += 1
        elif run:
            out.append(run)
            run = 0
    if run:
        out.append(run)
    return out


def transitions(seq: list[int]) -> int:
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)


def meta_hz(demo: Path) -> float | None:
    p = demo / "meta.json"
    if not p.exists():
        return None
    try:
        return float(json.loads(p.read_text(encoding="utf-8")).get("hz") or 0) or None
    except Exception:
        return None


def analyze(demo: Path) -> dict:
    rows = load(demo)
    if len(rows) < 10:
        return {"demo": demo.name, "error": "记录不足"}
    ts = [float(r["t"]) for r in rows]
    dt = [round((b - a) * 1000, 1) for a, b in zip(ts, ts[1:])]
    base_dt = st.median(dt)

    # 文件名时间戳 vs t
    offsets = []
    for r in rows:
        m = FNAME_TS.search(str(r.get("f", "")))
        if m:
            offsets.append(abs(float(m.group(1)) - float(r["t"])))
    gaps = [d for d in dt if d > base_dt * 1.8]

    per_action = {}
    for a in ACTIONS:
        seq = [int(r.get(a, 0)) for r in rows]
        if not any(seq):
            per_action[a] = {"duty": 0.0, "segments": 0, "median_hold_ms": 0.0, "short_holds": 0, "transitions": 0}
            continue
        h = holds(seq)
        per_action[a] = {
            "duty": round(sum(seq) / len(seq), 3),
            "segments": len(h),
            "median_hold_ms": round(st.median(h) * base_dt, 1),
            "min_hold_ms": round(min(h) * base_dt, 1),
            "short_holds": sum(1 for x in h if x <= 1),  # <=1 个采样点
            "transitions": transitions(seq),
        }

    illegal = {
        "left+right": sum(1 for r in rows if r.get("left") and r.get("right")),
        "accel+brake": sum(1 for r in rows if r.get("accel") and r.get("brake")),
    }
    declared = meta_hz(demo)
    actual = round(1000.0 / base_dt, 2) if base_dt else 0.0
    return {
        "demo": demo.name,
        "declared_hz": declared,
        "actual_hz": actual,
        "hz_mismatch": (round(abs(actual - declared) / declared, 3) if declared else None),
        "rows": len(rows),
        "duration_s": round(ts[-1] - ts[0], 2),
        "dt_median_ms": base_dt,
        "dt_mean_ms": round(st.mean(dt), 1),
        "dt_p95_ms": pct(dt, 0.95),
        "dt_max_ms": max(dt),
        "dt_stdev_ms": round(st.pstdev(dt), 2),
        "gaps_over_1p8x": len(gaps),
        "fname_ts_max_dev_ms": round(max(offsets) * 1000, 1) if offsets else None,
        "has_rs": "rs" in rows[0],
        "actions": per_action,
        "illegal": illegal,
    }


def render(results: list[dict], out: Path) -> str:
    lines = ["# 演示数据时序与动作粒度分析", "", "> 由 `tools/analyze_demo.py` 离线生成，不需要游戏。", ""]
    ok = [r for r in results if "error" not in r]
    err = [r for r in results if "error" in r]

    lines += ["## 1. 采样时序", "",
              "| 演示 | 帧数 | 时长(s) | 声明Hz | 实测Hz | 偏差 | dt中位(ms) | dt均值 | p95 | max | σ | >1.8×缺失 | 文件名偏差 max | rs |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ok:
        mm = r.get("hz_mismatch")
        mm_s = "—" if mm is None else f"{mm * 100:.0f}%"
        lines.append(
            f"| {r['demo']} | {r['rows']} | {r['duration_s']} | {r.get('declared_hz') or '—'} | "
            f"{r.get('actual_hz')} | {mm_s} | {r['dt_median_ms']} | {r['dt_mean_ms']} | "
            f"{r['dt_p95_ms']} | {r['dt_max_ms']} | {r['dt_stdev_ms']} | {r['gaps_over_1p8x']} | "
            f"{r['fname_ts_max_dev_ms']} | {'是' if r['has_rs'] else '否'} |"
        )

    mism = [r for r in ok if (r.get("hz_mismatch") or 0) > 0.10]
    lines += ["", "**判读**："]
    if mism:
        lines.append(
            f"- ⚠️ **{len(mism)}/{len(ok)} 段演示的实测采样率与 meta 声明值偏差 >10%**："
            + "，".join(f"{r['demo']}（声明 {r.get('declared_hz')}Hz，实测 {r.get('actual_hz')}Hz）" for r in mism[:6])
            + "。"
        )
        lines.append(
            "- 后果：按「帧序号」定义的时序偏移（如 -16 帧 = 800ms）实际跨度会变成 1000ms 以上；"
            "训练与推理两侧如果按不同帧率取帧，前瞻视野会出现 20%+ 的系统性错配。"
        )
    lines.append("- σ 与 p95 反映抖动；文件名偏差 < 1 帧说明文件名时间戳可信，可用于交叉校验；"
                 ">1.8× 缺失表示有掉帧（直接丢失那一段操作）。")
    lines.append("")

    lines += ["## 2. 动作粒度（关键：能否复现人类操作）", ""]
    for r in ok:
        lines += [f"### {r['demo']}", "",
                  "| 动作 | 占空比 | 段数 | 中位按住(ms) | 最短按住(ms) | ≤1帧的操作 | 状态切换次数 |",
                  "|---|---|---|---|---|---|---|"]
        for a in ACTIONS:
            d = r["actions"][a]
            if not d["segments"]:
                continue
            lines.append(f"| {a} | {d['duty']} | {d['segments']} | {d['median_hold_ms']} | "
                         f"{d.get('min_hold_ms', 0)} | {d['short_holds']} | {d['transitions']} |")
        lines += ["", f"非法组合：left+right = {r['illegal']['left+right']} 帧，"
                      f"accel+brake = {r['illegal']['accel+brake']} 帧", ""]

    lines += ["## 3. 结论", ""]
    if ok:
        short_total = sum(r["actions"][a]["short_holds"] for r in ok for a in ACTIONS)
        trans_total = sum(r["actions"][a]["transitions"] for r in ok for a in ACTIONS)
        lines += [
            f"- 全部演示共 {trans_total} 次按键状态切换，其中 {short_total} 次按住时长 ≤1 个采样周期（50ms）。",
            "- ≤50ms 的操作在 20Hz 标签里只剩「一个采样点是 1」，回放/BC 都只能近似还原；"
            "若回放失败，优先怀疑这一类操作被量化掉了。",
            "- dt 中位与 σ 见上表：抖动越大，回放的时间误差越大，应按「目标时刻」调度而不是「累计 sleep」。",
        ]
    if err:
        lines += ["", "以下演示被跳过：" + "，".join(f"{r['demo']}（{r['error']}）" for r in err)]
    text = "\n".join(lines) + "\n"
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", nargs="*", default=None)
    ap.add_argument("--out", default="docs/demo_timing_analysis.md")
    a = ap.parse_args()

    names = a.demos or sorted(p.name for p in DEMOS.iterdir() if p.is_dir())
    results = []
    for n in names:
        d = DEMOS / n
        if not d.is_dir():
            results.append({"demo": n, "error": "目录不存在"})
            continue
        r = analyze(d)
        results.append(r)
        print(f"{n}: {r.get('rows', 0)} 帧 dt中位={r.get('dt_median_ms')}ms σ={r.get('dt_stdev_ms')}ms")
    text = render(results, ROOT / a.out)
    print(f"\n报告已写入 {a.out}（{len(text)} 字符）")


if __name__ == "__main__":
    main()
