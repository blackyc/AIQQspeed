"""给一段跑圈录像打进度分（奖励信号）。

原理：用人工作为"参考轨迹"建 ORB 视觉索引，把每一帧匹配到参考轨迹上的位置，
再用单调约束（不能倒退）平滑，得到 0~100% 的进度曲线。

输出：
    max_progress  跑得最远的进度（0~1）—— 没跑完时用它当奖励
    lap_time      完成整圈的时间（若完成）—— 跑完时用它当奖励
    resets/back   复位次数、倒退次数

    python -m tools.score_run --run data/demos/demo_sp_20261214_021124_01
    python -m tools.score_run --run ... --json out.json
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
INDEX = ROOT / "data" / "cache" / "place_index.npz"
REF_DEMO = "demo_grip_20261214"          # 参考轨迹（人工，31 秒一圈）


def build_index(step: int = 4, size=(320, 200)) -> dict:
    if INDEX.exists():
        d = np.load(INDEX, allow_pickle=True)
        return {"des": list(d["des"]), "t": d["t"], "lap": float(d["lap"])}

    orb = cv2.ORB_create(600)
    ref = DEMOS / REF_DEMO
    rows = [json.loads(l) for l in (ref / "demo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("rs", 0) > 0.8]
    des_list, ts = [], []
    for r in rows[::step]:
        img = cv2.imread(str(ref / "frames" / r["f"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, size)
        kp, des = orb.detectAndCompute(img, None)
        if des is None or len(kp) < 25:
            continue
        des_list.append(des)
        ts.append(r["t"])
    ts = np.array(ts, float)
    lap = float(ts.max() - ts.min())
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INDEX, des=np.array(des_list, dtype=object), t=ts, lap=lap)
    return {"des": des_list, "t": ts, "lap": lap}


def score(run_dir: Path, idx: dict, stride: int = 4, min_good: int = 120) -> dict:
    """匹配矩阵 + 单调 DP：保证进度只能前进，误匹配不会被当成"跳很远"。"""
    orb = cv2.ORB_create(600)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    files = sorted(glob.glob(str(run_dir / "frames" / "*.jpg")))[::stride]
    refs = idx["des"]
    M = np.zeros((len(files), len(refs)), np.int16)
    for i, f in enumerate(files):
        img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, (320, 200))
        kp, des = orb.detectAndCompute(img, None)
        if des is None or len(kp) < 20:
            continue
        for j, d in enumerate(refs):
            M[i, j] = sum(1 for m in bf.match(des, d) if m.distance < 60)

    # 每帧是否有可信匹配
    ok = M.max(axis=1) >= min_good
    valid = np.nonzero(ok)[0]
    if len(valid) == 0:
        return {"frames": len(files), "max_progress": 0.0, "ref_t_max": 0.0,
                "back": len(files), "skipped": len(files), "curve": []}

    sub = M[valid]
    n, m = sub.shape
    NEG = -10_000
    score = np.where(sub >= min_good, sub.astype(np.int32), NEG)
    # DP：j 只能不降（允许停在同一位置），跳太多给惩罚
    dp = np.full((n, m), -1e9, np.int32)
    back = np.zeros((n, m), np.int32)
    dp[0] = score[0]
    for i in range(1, n):
        # 前缀最大值（j' <= j），跳步惩罚按 (j-j') 计
        run_best = np.full(m, -1e9, np.int32)
        run_arg = np.zeros(m, np.int32)
        best_v, best_j = -1e9, 0
        for j in range(m):
            cand = dp[i - 1, j] - 0
            if cand > best_v:
                best_v, best_j = cand, j
            # 允许从更小的 j 跳过来，但要扣 0.5*跳距
            if j > 0 and dp[i - 1, j - 1] - 1 > best_v:
                pass
            run_best[j], run_arg[j] = best_v, best_j
        # 跳步惩罚：从 best_j 到 j 的软惩罚
        penalty = (np.arange(m) - run_arg) * 0.8
        dp[i] = score[i] + run_best - np.maximum(0, penalty).astype(np.int32)
        back[i] = run_arg

    j = int(np.argmax(dp[-1]))
    path = []
    for i in range(n - 1, -1, -1):
        path.append((int(valid[i]), j))
        j = int(back[i, j]) if i > 0 else j
    path.reverse()
    prog = np.array([idx["t"][p[1]] for p in path], float)
    tmin = idx["t"].min()
    fracs = (prog - tmin) / max(1e-6, idx["lap"])
    steps = max(1, len(fracs) // 40)
    return {
        "frames": len(files),
        "matched": int(len(valid)),
        "max_progress": round(float(fracs.max()), 3),
        "ref_t_max": round(float(prog.max()), 1),
        "back": int((np.diff(prog) < -0.2).sum()),
        "skipped": int(len(files) - len(valid)),
        "curve": [round(float(x), 3) for x in fracs[::steps]],
    }


def centeredness(run_dir: Path, mask_path: Path, stride: int = 6) -> float | None:
    """车辆是否保持在中线：逐帧算掩码近端中心相对画面中线的偏移，返回 0~1。

    取近端（画面下方 35%）中心，偏移越大分越低；只看掩码可信的帧。
    """
    if not mask_path.exists():
        return None
    m = np.load(mask_path, mmap_mode="r")
    h, w = m.shape[1], m.shape[2]
    offs = []
    for i in range(0, len(m), stride):
        row = np.asarray(m[i])
        band = row[int(h * 0.62): int(h * 0.92)]
        ys = np.nonzero(band.any(axis=1))[0]
        if len(ys) < 6:
            continue
        cols = np.nonzero(band.any(axis=0))[0]
        if len(cols) < 12:
            continue
        c = (cols.min() + cols.max()) / 2.0 / w - 0.5
        offs.append(abs(c))
    if not offs:
        return None
    mean_off = float(np.mean(offs))
    return float(max(0.0, 1.0 - mean_off / 0.22))


def speed_profile(run_dir: Path, stride: int = 4) -> dict | None:
    """用相邻帧灰度差当速度代理（速度表读数不可靠，实测恒为 320）。

    返回 low_ratio（几乎不动的时间占比）、fast_ratio（高速占比）和分位参考。
    """
    files = sorted(glob.glob(str(run_dir / "frames" / "*.jpg")))[::stride]
    if len(files) < 5:
        return None
    prev, diffs = None, []
    for f in files:
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        g = cv2.resize(g, (160, 100), interpolation=cv2.INTER_AREA).astype(np.int16)
        if prev is not None:
            diffs.append(float(np.abs(g - prev).mean()))
        prev = g
    if len(diffs) < 5:
        return None
    d = np.array(diffs)
    p90 = float(np.percentile(d, 90))
    low = float((d < max(2.5, p90 * 0.12)).mean())      # 基本不动/极低速
    fast = float((d > p90 * 0.55).mean())               # 高速段
    return {"low_ratio": round(low, 3), "fast_ratio": round(fast, 3),
            "p90": round(p90, 1), "median": round(float(np.median(d)), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--json", default=None)
    ap.add_argument("--curve", action="store_true")
    a = ap.parse_args()

    idx = build_index()
    print(f"参考轨迹 {REF_DEMO}: {len(idx['des'])} 个关键帧，圈长 {idx['lap']:.1f}s")
    res = score(Path(a.run), idx, a.stride)
    print(f"帧 {res['frames']}（有效 {res.get('matched', 0)}） | 最远进度 {res['max_progress']:.1%} "
          f"| 倒退 {res['back']} | 无匹配 {res.get('skipped', 0)}")
    if a.curve:
        print("进度曲线:", res["curve"])
    if a.json:
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
