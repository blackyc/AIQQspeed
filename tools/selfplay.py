"""自进化闭环：模型自己跑 -> 按进度/圈速打分 -> 只学最好的几圈 -> 换代。

不是复刻人工，也不是我写规则开车：方向盘由网络输出，奖励只看"跑多远/多快"。

一轮流程（单局上限 60 秒，本图规则）：
    1. 用当前模型跑 K 局（每局 <=60s），每局存帧+动作+得分
    2. 按 (是否完赛, 圈速/进度) 排序，取前 topk
    3. 用「人工作品 + 被选中的自跑局」微调当前模型
    4. 记录代际；连续 patience 代无提升 -> 停止

    python -m tools.selfplay --gens 10 --eps 4 --topk 2 --secs 60
    python -m tools.selfplay --gens 1 --eps 2 --dry     # 只跑不训
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tools.score_run import build_index, centeredness, score, speed_profile

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "data" / "demos"
STATE = ROOT / "data" / "selfplay" / "state.json"
HUMAN = ["demo3_011312", "demo4_011906", "demo5_021640", "demo6_021814", "demo7_021945"]


def run_episode(model: str, secs: float, extra: list[str] | None = None) -> Path | None:
    before = {p.name for p in DEMOS.glob("demo_sp_*")}
    cmd = [sys.executable, "-m", "tools.evolve", "--rounds", "1", "--secs", str(secs),
           "--auto-start", "--retrain-after", "999", "--relax", "99999", "--model", model] + (extra or [])
    subprocess.run(cmd, cwd=str(ROOT), check=False)
    after = [p for p in DEMOS.glob("demo_sp_*") if p.name not in before]
    return max(after, key=lambda p: p.stat().st_mtime) if after else None


def ensure_state_cache(name: str) -> None:
    """给自跑局生成隐藏状态缓存（4 维/帧）。"""
    from qqracing.vision.road_state import road_state

    mp = ROOT / "data" / "cache" / f"{name}_mask_480x270.npy"
    sp = ROOT / "data" / "cache" / f"{name}_state_480x270.npy"
    if sp.exists() or not mp.exists():
        return
    m = np.load(mp, mmap_mode="r")
    S = np.stack([road_state(np.asarray(m[i])) for i in range(len(m))])
    np.save(sp, S.astype(np.float32))


def episode_score(run: Path, idx: dict, mask_path: Path | None = None) -> dict:
    s = score(run, idx, stride=6)
    s["dir"] = run.name
    c = centeredness(run, mask_path) if mask_path else None
    s["centered"] = round(c, 3) if c is not None else None
    sp = speed_profile(run)
    s.update(sp or {})
    # 奖励 = 进度 × 中线加成(0.7~1.0) × 低速惩罚(1 - 0.5*低速占比)
    low = float((sp or {}).get("low_ratio", 0.0))
    s["reward"] = round(float(s["max_progress"]) * (0.7 + 0.3 * (c or 0.0)) * (1.0 - 0.5 * low), 4)
    (run / "score.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return s


def key_of(s: dict) -> tuple:
    """排序键：完赛优先（圈速越小越好），否则看奖励（进度 × 中线加成）。"""
    lap = s.get("lap")
    if lap:
        return (1, -float(lap))
    return (0, float(s.get("reward", s.get("max_progress", 0.0))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--eps", type=int, default=4)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--secs", type=float, default=60)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--log", default=None, help="同时写一份日志文件")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--no-boost", action="store_true")
    ap.add_argument("--grip", action="store_true", help="抓地训练（漂移/喷气/道具标签清零）")
    ap.add_argument("--state", action="store_true", help="使用隐藏状态特征（4维）")
    ap.add_argument("--no-val", action="store_true", default=True, help="跳过验证（默认开）")
    a = ap.parse_args()

    if a.log:
        class _Tee:
            def __init__(self, *st):
                self.st = st
            def write(self, x):
                for t in self.st:
                    t.write(x)
                    try:
                        t.flush()
                    except Exception:  # noqa: BLE001
                        pass
                return len(x)
            def flush(self):
                for t in self.st:
                    t.flush()
            def isatty(self):
                return getattr(self.st[0], "isatty", lambda: False)()
        f = open(a.log, "a", encoding="utf-8")
        sys.stdout = _Tee(sys.__stdout__, f)
        sys.stderr = _Tee(sys.__stderr__, f)

    idx = build_index()
    model = a.model
    best = -1e9
    stall = 0
    STATE.parent.mkdir(parents=True, exist_ok=True)
    hist = []

    for g in range(a.gens):
        print(f"\n===== 第 {g+1}/{a.gens} 代 | 模型 {Path(model).name} =====")
        runs = []
        for e in range(a.eps):
            extra = (["--no-drift"] if a.no_drift else []) + (["--no-boost"] if a.no_boost else [])
            d = run_episode(model, a.secs, extra)
            if not d:
                print(f"  第{e+1}局：没产生数据，跳过")
                continue
            mp = ROOT / "data" / "cache" / f"{d.name}_mask_480x270.npy"
            if not mp.exists():
                subprocess.run([sys.executable, "-m", "tools.build_mask_cache", "--size", "480x270",
                                "--demos", d.name], cwd=str(ROOT), check=False)
            ensure_state_cache(d.name)
            s = episode_score(d, idx, mp)
            print(f"  第{e+1}局 {d.name}: 进度 {s['max_progress']:.1%} 中线 {s['centered']} "
                  f"低速 {s.get('low_ratio')} 高速 {s.get('fast_ratio')} 奖励 {s['reward']:.3f}")
            runs.append((key_of(s), d, s))

        if not runs:
            print("本代全部失败，停止")
            break

        runs.sort(key=lambda x: x[0], reverse=True)
        top = runs[: a.topk]
        this_best = runs[0][0]
        best_so_far = runs[0][2].get("max_progress", 0)
        print(f"  选中 {len(top)} 局用于训练：" + ", ".join(f"{d.name}({s['max_progress']:.0%})" for _, d, s in top))

        score_val = this_best[0] * 1000 + this_best[1]
        if score_val > best + 1e-6:
            best, stall = score_val, 0
            mark = "↑ 新最好"
        else:
            stall += 1
            mark = f"→ 未提升({stall}/{a.patience})"
        hist.append({"gen": g + 1, "best": round(float(best_so_far), 3),
                     "picked": [d.name for _, d, _ in top], "note": mark})
        STATE.write_text(json.dumps({"history": hist, "model": model}, ensure_ascii=False, indent=2),
                         encoding="utf-8")
        print("  " + mark)
        if stall >= a.patience:
            print("连续无提升，判定收敛，停止")
            break
        if a.dry:
            continue

        dirs = HUMAN + [d.name for _, d, _ in top]
        out = ROOT / "data" / "models" / f"sp_g{g+1}_{time.strftime('%H%M%S')}.pt"
        t_mark = time.time()
        cmd = [sys.executable, "-m", "tools.train_bc", "--epochs", str(a.epochs),
               "--size", "480x270", "--width", "64", "--skip-start", "1.0", "--mask",
               "--bs", "64", "--dirs", ",".join(dirs), "--init", model,
               "--lr", str(a.lr)]
        if a.grip:
            cmd.append("--grip")
        if a.state:
            cmd.append("--state")
        if a.no_val:
            cmd.append("--no-val")
        print(f"  [训练] {len(dirs)} 个数据源 -> {out.name}（{a.epochs} 轮，带进度条）")
        subprocess.run(cmd, cwd=str(ROOT), check=False)
        fresh = [p for p in (ROOT / "data" / "models").glob("bc_*.pt") if p.stat().st_mtime >= t_mark - 1]
        if fresh:
            model = str(max(fresh, key=lambda p: p.stat().st_mtime))
            print("  新模型:", Path(model).name)

    print("\n代际记录:", json.dumps(hist, ensure_ascii=False))


if __name__ == "__main__":
    main()
