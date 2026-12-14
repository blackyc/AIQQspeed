"""录制数据质检：一段录完先跑它，别等训练才发现标签是废的。

检查项（都是踩过的坑）：
    1. 帧率：meta.hz_measured 与目标偏差 >10% -> 历史数据就是这么废的（声明 20Hz 实测 15.87Hz）
    2. 按键滞后：每帧 key_age_ms 中位/最大 —— 大了说明桥跟不上，标签与画面错位
    3. 事件流：keys_events.jsonl 是否存在、事件数、每个键的按下次数与时长分布
    4. 动作占空比：accel 应该 .6~.98；若无键帧 >5% 或 accel=0 说明录制时没读到位
    5. 比赛段：首个 accel 到最后一个按键动作的时长，应当接近一圈（30~45s）

用法：
    python -m tools.qc_recording                    # 检查最新一段
    python -m tools.qc_recording --run demo_2026...   # 指定目录名
    python -m tools.qc_recording --all              # 全部扫一遍
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "data" / "demos"
ACTIONS = ["accel", "nitro", "brake", "left", "right", "drift", "item"]


def _load(path: Path) -> tuple[dict, list[dict], list[dict]]:
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8")) if (path / "meta.json").exists() else {}
    rows = [json.loads(l) for l in (path / "demo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ev = []
    p = path / "keys_events.jsonl"
    if p.exists():
        ev = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return meta, rows, ev


def _segments(rows: list[dict], key: str) -> list[tuple[float, float, int]]:
    out, s = [], None
    for i, r in enumerate(rows):
        b = int(r.get(key, 0))
        if b and s is None:
            s = i
        if not b and s is not None:
            out.append((rows[s]["t"], rows[i - 1]["t"], i - s))
            s = None
    if s is not None:
        out.append((rows[s]["t"], rows[-1]["t"], len(rows) - s))
    return out


def _event_durations(ev: list[dict]) -> dict[str, list[float]]:
    """由事件流算每个键的按下时长（ms）。"""
    down: dict[str, float] = {}
    dur: dict[str, list[float]] = {}
    for e in ev:
        k, t, d = e.get("key"), float(e.get("t", 0.0)), int(e.get("down", 0))
        if d:
            down[k] = t
        elif k in down:
            dur.setdefault(k, []).append(round((t - down.pop(k)) * 1000.0, 1))
    return dur


def qc(path: Path, verbose: bool = True) -> dict:
    meta, rows, ev = _load(path)
    # 回放灌入的数据集（ref_*）：动作标签来自屏幕面板解码，已实测不可靠，
    # 这里只校验画面/帧率/几何，不拿动作指标判它死活。
    labels_ok = not path.name.startswith("ref_")
    n = len(rows)
    res: dict = {"run": path.name, "frames": n, "issues": [], "warn": []}
    if n < 60:
        res["issues"].append(f"帧数太少({n})")
        return res

    t = np.array([r["t"] for r in rows], float)
    dt = np.diff(t)
    med_dt = float(np.median(dt)) if len(dt) else 0.0
    hz_meas = round(1.0 / med_dt, 2) if med_dt > 0 else 0.0
    hz_decl = float(meta.get("hz_declared") or meta.get("hz") or 0.0)
    res["hz"] = {"declared": hz_decl, "measured": hz_meas}
    if hz_decl and abs(hz_meas - hz_decl) / hz_decl > 0.10:
        res["issues"].append(f"帧率偏差 {hz_meas} vs {hz_decl} (>10%)")

    if any("key_age_ms" in r for r in rows):
        ages = np.array([r.get("key_age_ms", 0.0) for r in rows], float)
        res["key_age_ms"] = {"median": round(float(np.median(ages)), 1),
                             "p95": round(float(np.percentile(ages, 95)), 1),
                             "max": round(float(ages.max()), 1)}
        if np.median(ages) > 15:
            res["issues"].append(f"按键滞后中位 {np.median(ages):.0f}ms >15ms（标签与画面错位）")
        elif np.percentile(ages, 95) > 40:
            res["warn"].append(f"按键滞后 p95 {np.percentile(ages, 95):.0f}ms 偏高")
    else:
        res["warn"].append("没有 key_age_ms 字段（旧版录制，无法判断错位）")

    duty = {k: round(float(np.mean([r.get(k, 0) for r in rows])), 3) for k in ACTIONS}
    res["duty"] = {k: v for k, v in duty.items() if v}
    zero_key = float(np.mean([1 if not any(r.get(k, 0) for k in ACTIONS) else 0 for r in rows]))
    res["no_key_ratio"] = round(zero_key, 3)
    if not labels_ok:
        res["labels"] = "不可信（回放面板解码，仅取画面/几何）"
    else:
        res["labels"] = "可信（桥上事件流）"
        if duty["accel"] < 0.30:
            res["issues"].append(f"油门占空比只有 {duty['accel']}（录制时按键没读到？）")
        if zero_key > 0.10:
            res["issues"].append(f"无键帧占比 {zero_key:.0%}（>10%，标签有大量空洞）")

    segs = {k: _segments(rows, k) for k in ("accel", "left", "right", "drift", "nitro")}
    res["segments"] = {k: len(v) for k, v in segs.items() if v}
    d = np.array([s[2] for s in segs["drift"]]) if segs["drift"] else np.array([])
    if len(d):
        res["drift_ms"] = {"count": int(len(d)),
                           "median": int(np.median(d) * med_dt * 1000),
                           "max": int(d.max() * med_dt * 1000),
                           "at": [round(s[0], 2) for s in segs["drift"]][:8]}

    if ev:
        dur = _event_durations(ev)
        res["events"] = {"n": len(ev),
                         "per_key": {k: {"downs": len(v), "med_ms": round(float(np.median(v)), 1),
                                         "min_ms": round(float(np.min(v)), 1)}
                                     for k, v in dur.items()}}
        short = [x for v in dur.values() for x in v if x < 16]
        if short:
            res["warn"].append(f"{len(short)} 次按键短于 16ms（可能是抖动噪声）")
    else:
        res["warn"].append("没有 keys_events.jsonl（不是新版 120Hz 录制）")

    # 比赛段估计：首个油门 -> 最后一个动作
    act_t = [r["t"] for r in rows if any(r.get(k, 0) for k in ACTIONS)]
    if act_t:
        res["race_span_s"] = round(max(act_t) - min(act_t), 2)

    # 抽 8 帧拼条，方便一眼看画面对不对
    files = sorted(glob.glob(str(path / "frames" / "*.jpg")))
    if files:
        idx = np.linspace(0, len(files) - 1, 8).astype(int)
        tiles = []
        for i in idx:
            im = cv2.imread(files[i])
            if im is not None:
                tiles.append(cv2.resize(im, (320, 200)))
        if tiles:
            strip = np.concatenate(tiles, axis=1)
            out = ROOT / "data" / "tmp" / f"qc_{path.name}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), strip)
            res["strip"] = str(out)

    if verbose:
        print(f"\n=== {path.name} ===")
        print(f"帧 {n} ｜ 实测 {hz_meas}Hz（目标 {hz_decl or '-'}）｜ 比赛段 {res.get('race_span_s', '-')}s")
        if "key_age_ms" in res:
            a = res["key_age_ms"]
            print(f"按键滞后 中位 {a['median']}ms  p95 {a['p95']}ms  max {a['max']}ms")
        print(f"标签 {res.get('labels')}")
        print(f"占空比 {res['duty']} ｜ 无键帧 {res['no_key_ratio']:.1%}")
        print(f"段数 {res['segments']}")
        if "drift_ms" in res:
            print(f"漂移 {res['drift_ms']['count']} 段，中位 {res['drift_ms']['median']}ms，"
                  f"最长 {res['drift_ms']['max']}ms，时刻 {res['drift_ms']['at']}")
        if "events" in res:
            print(f"事件 {res['events']['n']} 条: " + ", ".join(
                f"{k}×{v['downs']}(中位{v['med_ms']}ms)" for k, v in res["events"]["per_key"].items()))
        if res.get("strip"):
            print(f"预览条 -> {res['strip']}")
        for m in res["issues"]:
            print(f"  [FAIL] {m}")
        for m in res["warn"]:
            print(f"  [WARN] {m}")
        print("  结论:", "不可用" if res["issues"] else ("可用（有小问题）" if res["warn"] else "通过"))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    if a.all:
        dirs = [d for d in sorted(DEMOS.iterdir()) if d.is_dir() and (d / "demo.jsonl").exists()]
    elif a.run:
        dirs = [DEMOS / a.run]
    else:
        cands = [d for d in DEMOS.iterdir() if d.is_dir() and (d / "demo.jsonl").exists()]
        dirs = [max(cands, key=lambda d: d.stat().st_mtime)] if cands else []
    if not dirs:
        raise SystemExit("没有找到任何数据集目录")

    out = [qc(d) for d in dirs]
    if a.json:
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告 -> {a.json}")


if __name__ == "__main__":
    main()
