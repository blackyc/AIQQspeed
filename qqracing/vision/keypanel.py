"""回放按键面板：真实坐标 + 数据驱动阈值。

坐标来源（不是拍的）：对整段录像逐像素统计「cyanness 的 p95-p5」动态范围，
变化最大的区域就是键帽；实测（1280×800）键帽中心见 CENTERS。

三条硬结论（2026-12-14 实测四段回放）：
    1. 面板布局固定：上排 Shift(宽) W ↑ R，下排 Ctrl ← ↓ →；
    2. 有些键整段不变 —— 那不是"没读到"，是这一段确实没按
       （例如开了自动油门时 ↑ 全程不亮：四段里 30"97 与 36"13 就是）；
    3. 老街管道是右手环线：不漂的跑法只有 → 变化，没有 ←（漂移时才需要 ← 反打）。

所以标定必须**按视频**做：每个键要么给出阈值，要么判为「本段未使用」。
"""
from __future__ import annotations

import cv2
import numpy as np

# 键帽中心（1280×800 原生，由动态范围图实测）
CENTERS: dict[str, tuple[int, int]] = {
    "SHIFT": (90, 545), "W": (177, 542), "UP": (231, 542), "R": (282, 542),
    "CTRL": (92, 607), "LEFT": (181, 607), "DOWN": (232, 607), "RIGHT": (306, 607),
}
# 采样半宽/半高（键帽约 44×32，取中间 13×9 避开边缘阴影）
HALF = (6, 4)

RANGE_UNUSED = 40.0   # 动态范围低于此：本段没按过这个键


def _cyanness(patch: np.ndarray) -> float:
    p = patch.astype(np.float32)
    return float((p[..., 0].mean() + p[..., 1].mean()) / 2.0 - p[..., 2].mean())


def _patch(img: np.ndarray, key: str) -> np.ndarray:
    cx, cy = CENTERS[key]
    hx, hy = HALF
    return img[max(0, cy - hy):cy + hy + 1, max(0, cx - hx):cx + hx + 1]


def series(video: str, stride: int = 3, max_frames: int = 3000) -> dict[str, np.ndarray]:
    """按 stride 抽样，给出每个键的 cyanness 时间序列。"""
    cap = cv2.VideoCapture(video)
    out = {k: [] for k in CENTERS}
    i = 0
    while i < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0 and frame.shape[:2] == (800, 1280):
            for k in CENTERS:
                out[k].append(_cyanness(_patch(frame, k)))
        i += 1
    cap.release()
    return {k: np.asarray(v, np.float32) for k, v in out.items()}


def _otsu(a: np.ndarray) -> float | None:
    """一维 Otsu；单峰（该段没按过）返回 None。"""
    if len(a) < 20:
        return None
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < RANGE_UNUSED:
        return None
    best_t, best_v = lo, np.inf
    for t in np.linspace(lo, hi, 64):
        m = a <= t
        n0, n1 = int(m.sum()), int((~m).sum())
        if n0 < 10 or n1 < 10:
            continue
        v = n0 * a[m].var() + n1 * a[~m].var()
        if v < best_v:
            best_v, best_t = v, float(t)
    return best_t


def calibrate(video: str, stride: int = 3, max_frames: int = 3000) -> dict[str, float | None]:
    """每键阈值；None = 本段未使用（永不触发）。"""
    ser = series(video, stride=stride, max_frames=max_frames)
    return {k: _otsu(v) for k, v in ser.items()}


def used_keys(thr: dict[str, float | None]) -> list[str]:
    return [k for k, t in thr.items() if t is not None]


def auto_throttle(thr: dict[str, float | None]) -> bool:
    """↑ 全程不亮 => 这一段是自动油门（车自己给油）。"""
    return thr.get("UP") is None


def read_keys(frame: np.ndarray, thr: dict[str, float | None]) -> list[str]:
    out = []
    for k, t in thr.items():
        if t is None:
            continue
        if _cyanness(_patch(frame, k)) > t:
            out.append(k)
    return out


def repair(keys_per_frame: list[list[str]], max_hole: int = 6) -> list[list[str]]:
    """补面板闪烁造成的短暂漏检（<=6 帧 = 100ms）。只补短洞，不改真实换手。"""
    if not keys_per_frame:
        return keys_per_frame
    names = sorted({k for f in keys_per_frame for k in f})
    out = [set(f) for f in keys_per_frame]
    n = len(out)
    for k in names:
        v = [k in f for f in out]
        i = 0
        while i < n:
            if v[i]:
                i += 1
                continue
            j = i
            while j < n and not v[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_hole:
                for m in range(i, j):
                    out[m].add(k)
                    v[m] = True
            i = j
    return [sorted(s) for s in out]


def scores(frame: np.ndarray) -> dict[str, float]:
    return {k: _cyanness(_patch(frame, k)) for k in CENTERS}
