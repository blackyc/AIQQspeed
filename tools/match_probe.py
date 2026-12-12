"""离线预研：卡通赛道上「同一弯能否对齐」（v2 阶段 1.1）。

三个方案做对比，全部离线、CPU、只用演示帧：
  A. ORB 特征 + RANSAC 单应性 —— 相邻帧是否可跟踪
  B. ORB 特征 —— 跨演示（不同圈）同一位置能否匹配
  C. HSV 颜色直方图 + 最近邻 —— 跨演示匹配（纹理少时的备选）

用法：
    python -m tools.match_probe                       # 默认 demo5/6/7
    python -m tools.match_probe --step 60 --out docs/matching_prestudy.md
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEMOS = ROOT / "data" / "demos"


def frames_of(demo: Path, step: int, limit: int | None = None) -> list[Path]:
    """优先按 demo.jsonl 的 rs 只取「比赛」阶段的帧，避免房间/加载画面污染对齐结果。"""
    log = demo / "demo.jsonl"
    rows = []
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    rows.sort(key=lambda r: float(r.get("t", 0.0)))
    if rows and "rs" in rows[0]:
        rows = [r for r in rows if float(r.get("rs") or 0.0) >= 0.9]
    paths = [demo / "frames" / r["f"] for r in rows if (demo / "frames" / r["f"]).exists()]
    if not paths:
        paths = sorted((demo / "frames").glob("*.jpg"))
    out = paths[::step]
    return out[:limit] if limit else out


def load(p: Path, scale: float = 0.5) -> np.ndarray:
    img = cv2.imread(str(p))
    if img is None:
        return np.zeros((1, 1, 3), np.uint8)
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def orb_pairs(a: np.ndarray, b: np.ndarray, orb) -> tuple[int, int, float]:
    """返回 (a 关键点数, b 关键点数, RANSAC 内点占比)。"""
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return len(ka or []), len(kb or []), 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        m = bf.knnMatch(da, db, k=2)
    except cv2.error:
        return len(ka), len(kb), 0.0
    good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 8:
        return len(ka), len(kb), 0.0
    src = np.float32([ka[g.queryIdx].pt for g in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[g.trainIdx].pt for g in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    ratio = float(mask.mean()) if mask is not None else 0.0
    return len(ka), len(kb), ratio


def hist_sig(a: np.ndarray, bins=(24, 12)) -> np.ndarray:
    hsv = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, list(bins), [0, 180, 0, 256]).astype(np.float32)
    return h.flatten() / (h.sum() + 1e-6)


def hist_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    r = np.empty_like(order, dtype=np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    return r


def spearman(x: list[float], y: list[float]) -> float:
    """无 scipy 依赖的秩相关；对齐结果应随时间单调（rho 接近 +1）。"""
    if len(x) < 3:
        return 0.0
    rx, ry = _rank(np.asarray(x, float)), _rank(np.asarray(y, float))
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 1e-9 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", nargs="*", default=["demo5_021640", "demo6_021814", "demo7_021945"])
    ap.add_argument("--step", type=int, default=45, help="抽帧步长（帧）")
    ap.add_argument("--limit", type=int, default=40, help="每段最多抽多少帧")
    ap.add_argument("--out", default="docs/matching_prestudy.md")
    a = ap.parse_args()

    dirs = [DEMOS / d for d in a.demos if (DEMOS / d).exists()]
    if len(dirs) < 2:
        raise SystemExit("至少需要两段演示")

    orb = cv2.ORB_create(nfeatures=1200, fastThreshold=8)
    cache: dict[str, list[np.ndarray]] = {}
    sigs: dict[str, list[np.ndarray]] = {}
    for d in dirs:
        fs = frames_of(d, a.step, a.limit)
        cache[d.name] = [load(p) for p in fs]
        sigs[d.name] = [hist_sig(f) for f in cache[d.name]]
        print(f"{d.name}: {len(fs)} 帧")

    # A. 相邻帧 ORB（可跟踪性）
    print("A) 相邻帧 ORB ...")
    adj = {}
    for name, imgs in cache.items():
        ratios, kps = [], []
        for x, y in zip(imgs, imgs[1:]):
            ka, kb, r = orb_pairs(x, y, orb)
            ratios.append(r)
            kps.append(min(ka, kb))
        adj[name] = {
            "n": len(ratios),
            "kp_median": int(np.median(kps)) if kps else 0,
            "inlier_median": round(float(np.median(ratios)), 3) if ratios else 0.0,
            "inlier_mean": round(float(np.mean(ratios)), 3) if ratios else 0.0,
            "fail_ratio_lt_0.2": round(float(np.mean([r < 0.2 for r in ratios])), 3) if ratios else 0.0,
        }

    # B/C. 跨演示对齐（不同圈同一位置）
    print("B) 跨演示 ORB ...")
    cross = []
    base = dirs[0].name
    for other in [d.name for d in dirs[1:]]:
        A, B = cache[base], cache[other]
        best_idx, orb_r, hist_d = [], [], []
        for i, fa in enumerate(A[: min(len(A), 12)]):
            row_r, row_d = [], []
            for j, fb in enumerate(B):
                _, _, r = orb_pairs(fa, fb, orb)
                row_r.append(r)
                row_d.append(hist_dist(sigs[base][i], sigs[other][j]))
            j_orb = int(np.argmax(row_r))
            j_hist = int(np.argmin(row_d))
            best_idx.append((i, j_orb, j_hist))
            orb_r.append(row_r[j_orb])
            hist_d.append(row_d[j_hist])
        i_list = [x[0] for x in best_idx]
        rho_orb = spearman(i_list, [x[1] for x in best_idx])
        rho_hist = spearman(i_list, [x[2] for x in best_idx])
        # 单调违例：后一帧的匹配位置反而更小
        viol = sum(1 for u, v in zip([x[1] for x in best_idx], [x[1] for x in best_idx][1:]) if v < u)
        viol_h = sum(1 for u, v in zip([x[2] for x in best_idx], [x[2] for x in best_idx][1:]) if v < u)
        cross.append({
            "pair": f"{base} vs {other}",
            "frames": len(best_idx),
            "orb_best_inlier_median": round(float(np.median(orb_r)), 3),
            "orb_hit_rate_gt_0.3": round(float(np.mean([r > 0.3 for r in orb_r])), 3),
            "hist_best_dist_median": round(float(np.median(hist_d)), 3),
            "orb_vs_hist_agree": round(float(np.mean([abs(x[1] - x[2]) <= 2 for x in best_idx])), 3),
            "rho_time_orb": round(rho_orb, 3),
            "rho_time_hist": round(rho_hist, 3),
            "nonmono_orb": viol,
            "nonmono_hist": viol_h,
        })
        print(f"  {cross[-1]}")

    # 报告
    lines = ["# 赛道视觉对齐预研（离线）", "",
             f"> 由 `tools/match_probe.py` 生成；抽帧步长 {a.step}，每段上限 {a.limit} 帧，图像缩放到 0.5×。", "",
             "## 1. 相邻帧可跟踪性（ORB + RANSAC 内点占比）", "",
             "| 演示 | 帧对 | 关键点中位 | 内点占比中位 | 内点均值 | 内点<0.2 的比例 |",
             "|---|---|---|---|---|---|"]
    for name, s in adj.items():
        lines.append(f"| {name} | {s['n']} | {s['kp_median']} | {s['inlier_median']} | {s['inlier_mean']} | {s['fail_ratio_lt_0.2']} |")

    lines += ["", "**判读**：内点占比 < 0.2 的帧对占比越高，说明这段画面越难做帧间视觉里程计"
                  "（卡通大面积纯色、缺少角点）。若该值偏高，阶段 1 的 ORB 建图路线需要换方案。", ""]

    lines += ["## 2. 跨演示对齐（同一张图不同圈）", "",
              "| 组合 | 参与帧 | ORB 最佳内点中位 | ORB 命中率(>0.3) | 直方图最佳距离中位 | ORB 与直方图一致率(±2帧) |",
              "|---|---|---|---|---|---|"]
    for c in cross:
        lines.append(f"| {c['pair']} | {c['frames']} | {c['orb_best_inlier_median']} | {c['orb_hit_rate_gt_0.3']} | "
                     f"{c['hist_best_dist_median']} | {c['orb_vs_hist_agree']} |")

    lines += ["", "### 时间单调性（真正决定能不能定位）", "",
              "| 组合 | ρ(时间, ORB最佳位置) | ρ(时间, 直方图最佳位置) | 非单调次数(ORB) | 非单调次数(直方图) |",
              "|---|---|---|---|---|"]
    for c in cross:
        lines.append(f"| {c['pair']} | {c['rho_time_orb']} | {c['rho_time_hist']} | {c['nonmono_orb']} | {c['nonmono_hist']} |")

    lines += ["", "**判读（关键）**：ORB 的「最佳内点率」在这里没有判别力——卡通场景到处是相似纹理，"
                  "RANSAC 很容易在错误配对上拟合出高内点率。真正能判断可用性的是**时间单调性**："
                  "只有当 i 增大时匹配位置 j 也单调增大（ρ 接近 +1、非单调次数接近 0），才说明匹配对应的是"
                  "赛道上同一处；否则只是「匹配到了某个看起来差不多的位置」。", ""]

    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告: {out}")
    (ROOT / "data" / "reports" / "match_probe.json").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "reports" / "match_probe.json").write_text(
        json.dumps({"adjacent": adj, "cross": cross, "step": a.step, "limit": a.limit}, ensure_ascii=False, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"耗时 {time.time() - t:.1f}s")
