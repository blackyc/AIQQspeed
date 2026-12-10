"""路面感知 v3：颜色自适应 + 走廊追踪（corridor tracking）。

为什么这样做：卡通场景里墙面/天空也可能是灰色低饱和，单纯颜色阈值会把墙算成路。
从车头正前方的路面（一定是路）出发，逐行向上扩展"同一条走廊"，
任何不连续或被墙隔开的像素自动被排除。

输出按"屏幕坐标"给出：offset 就是路中心相对画面中线的偏移，
>0 表示路在右边 -> 该向右打方向。不需要知道世界坐标。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class RoadInfo:
    offset: float  # 近端路中心相对画面中线（-0.5..0.5）
    width: float  # 近端路宽 / 画面宽
    bend: float  # 远端中心 - 近端中心，>0 表示前方向右弯
    rows: int
    conf: float
    left: float = 0.0
    right: float = 0.0
    mask: np.ndarray | None = None
    track: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.rows >= 6 and self.conf > 0.25


REF_Y = (0.93, 0.985)
REF_X = (0.46, 0.54)
START_Y = 0.90
END_Y = 0.30
ROW_STEP = 4
OVERLAP_TOL = 0.06  # 相邻行走廊允许的最大断裂（占画面宽）


def reference_chroma(img: np.ndarray) -> tuple[float, float]:
    h, w = img.shape[:2]
    patch = img[int(h * REF_Y[0]) : int(h * REF_Y[1]), int(w * REF_X[0]) : int(w * REF_X[1])]
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    med = np.median(lab, axis=0)
    return float(med[1]), float(med[2])


def color_mask(img: np.ndarray, a_ref: float, b_ref: float, thr: float = 14.0) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    da = lab[:, :, 1] - a_ref
    db = lab[:, :, 2] - b_ref
    dist = np.sqrt(da * da + db * db)
    m = (dist < thr).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)


def _runs(row: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(row)
    if idx.size == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[0, splits + 1]
    ends = np.r_[splits, idx.size - 1]
    return [(int(idx[s]), int(idx[e])) for s, e in zip(starts, ends)]


def trace_corridor(mask: np.ndarray, start_y: int, end_y: int, step: int = ROW_STEP) -> list[tuple[int, int, int]]:
    """从 start_y 向上追踪走廊，返回 [(y, left, right), ...]。"""
    h, w = mask.shape[:2]
    cx = w // 2
    first = None
    for r in _runs(mask[start_y] > 0):
        if r[0] <= cx <= r[1]:
            first = r
            break
    if first is None:
        # 车头正前方不是路 -> 退化为包含中线最近的那一段
        runs = _runs(mask[start_y] > 0)
        if not runs:
            return []
        first = min(runs, key=lambda r: min(abs(r[0] - cx), abs(r[1] - cx)))
    track = [(start_y, first[0], first[1])]
    prev = first
    tol = int(OVERLAP_TOL * w)
    for y in range(start_y - step, end_y, -step):
        cand = None
        best_gap = 10**9
        for r in _runs(mask[y] > 0):
            gap = max(0, r[0] - prev[1], prev[0] - r[1])
            if gap <= tol and gap < best_gap:
                cand, best_gap = r, gap
        if cand is None:
            break
        track.append((y, cand[0], cand[1]))
        prev = cand
    return track


def analyze(img: np.ndarray, debug: bool = False, thr: float = 14.0) -> RoadInfo:
    h, w = img.shape[:2]
    a_ref, b_ref = reference_chroma(img)
    m = color_mask(img, a_ref, b_ref, thr)
    y_start, y_end = int(h * START_Y), int(h * END_Y)
    track = trace_corridor(m, y_start, y_end)
    if len(track) < 3:
        return RoadInfo(0.0, 0.0, 0.0, len(track), 0.0, mask=m if debug else None, track=track)

    # 近端取底线附近 30%，远端取最上面 35%
    n_near = max(2, int(len(track) * 0.3))
    near = track[:n_near]
    far = track[-max(2, int(len(track) * 0.35)) :]
    near_c = float(np.mean([((l + r) / 2.0 / w - 0.5) for _, l, r in near]))
    near_w = float(np.mean([(r - l) / w for _, l, r in near]))
    far_c = float(np.mean([((l + r) / 2.0 / w - 0.5) for _, l, r in far]))
    left = float(np.mean([l for _, l, _ in near]) / w)
    right = float(np.mean([r for _, _, r in near]) / w)
    span = min(1.0, len(track) / max(1, (y_start - y_end) / ROW_STEP))
    conf = float(np.clip(span, 0, 1) * np.clip(near_w / 0.35, 0, 1))
    return RoadInfo(near_c, near_w, far_c - near_c, len(track), conf, left, right, m if debug else None, track)


def overlay(img: np.ndarray, info: RoadInfo) -> np.ndarray:
    out = img.copy()
    h, w = img.shape[:2]
    if info.mask is not None and info.track:
        for y, l, r in info.track:
            cv2.line(out, (l, y), (r, y), (0, 200, 0), 1)
    if info.track:
        y0 = info.track[0][0]
        y1 = info.track[-1][0]
        c0 = int((info.left + info.right) / 2 * w)
        cf = int((info.offset + info.bend + 0.5) * w)
        cv2.line(out, (c0, y0), (cf, y1), (0, 0, 255), 2)
        cv2.line(out, (w // 2, y0), (w // 2, y1), (255, 0, 0), 1)
    cv2.putText(out, f"off={info.offset:+.3f} wid={info.width:.2f} bend={info.bend:+.3f} rows={info.rows} conf={info.conf:.2f}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    return out
