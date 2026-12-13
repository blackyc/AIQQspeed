"""前视白线（3D 赛道引导线/路缘线）几何提取。

画面里那条白色细线是世界空间里的走线标记：透视、有厚度、末端收头。
它比"分割沥青路面"稳得多——线是纯白细线，背景是沥青/墙面。

输出（屏幕坐标，不涉及世界坐标）：
  offset : 近端线中心 - 画面中线（归一化 -0.5..0.5），>0 线在右边 -> 该向右
  bend   : 远端中心 - 近端中心（同一尺度），>0 表示前方向右弯
  curl   : 二阶项，弯的"急"程度
  length : 线在画面上的纵向跨度（px），越短说明前方被挡/转弯更急
  width  : 近端线宽（px），可作为"距离"的粗略代理

追踪方式：从最底下一行"贴着画面中线"的白线起，逐行向上找最近的连续段，
断裂即停（被墙/车遮挡时自然截断，不会乱连）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# 只在车头前方的梯形区域里找（避免左侧 UI、右侧面板、上方 HUD）
X_LO, X_HI = 0.12, 0.95
Y_LO, Y_HI = 0.42, 0.94
ROW_STEP = 4
RUN_MIN, RUN_MAX = 3, 46  # 线宽范围（px，1280 宽下）
JUMP_TOL = 0.05  # 相邻行中心允许的最大横向跳变（占画面宽）
WHITE_S, WHITE_V = 48, 168


@dataclass
class GuideInfo:
    ok: bool
    offset: float = 0.0
    bend: float = 0.0
    curl: float = 0.0
    length: float = 0.0
    width: float = 0.0
    rows: int = 0
    pts: list[tuple[int, int, int]] = field(default_factory=list)  # (x, y, 行内宽)
    mask: np.ndarray | None = None

    def as_dict(self) -> dict:
        return {"ok": self.ok, "off": round(self.offset, 4), "bend": round(self.bend, 4),
                "curl": round(self.curl, 3), "len": round(self.length, 1), "wid": round(self.width, 1), "rows": self.rows}


def _fit(img: np.ndarray) -> np.ndarray:
    if img.shape[0] == 800 and img.shape[1] == 1280:
        return img
    return cv2.resize(img, (1280, 800), interpolation=cv2.INTER_AREA)


def white_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    return (((s <= WHITE_S) & (v >= WHITE_V)).astype(np.uint8)) * 255


def _runs(row: np.ndarray, lo: int, hi: int) -> list[tuple[int, int]]:
    idx = np.flatnonzero(row[lo:hi] > 0)
    if idx.size == 0:
        return []
    idx = idx + lo
    splits = np.flatnonzero(np.diff(idx) > 2)
    starts = np.r_[0, splits + 1]
    ends = np.r_[splits, idx.size - 1]
    out = []
    for s, e in zip(starts, ends):
        a, b = int(idx[s]), int(idx[e])
        if RUN_MIN <= (b - a + 1) <= RUN_MAX:
            out.append((a, b))
    return out


def analyze(img: np.ndarray, debug: bool = False) -> GuideInfo:
    img = _fit(img)
    h, w = img.shape[:2]
    m = white_mask(img)
    y_bot, y_top = int(h * Y_HI), int(h * Y_LO)
    xlo, xhi = int(w * X_LO), int(w * X_HI)

    # 多个起点各追一条链，取最长的（单起点容易被旁边车道线/终点线带偏）
    tol = int(JUMP_TOL * w)
    seeds: list[tuple[int, int, int]] = []
    for y in range(y_bot, max(y_top, y_bot - ROW_STEP * 10), -ROW_STEP):
        for r in _runs(m[y], xlo, xhi):
            seeds.append((y, r[0], r[1]))
        if len(seeds) >= 40:
            break

    def trace(y0: int, x1_: int, x2_: int) -> list[tuple[int, int, int, int]]:
        out = [(y0, x1_, x2_, (x1_ + x2_) / 2)]
        prev = out[0][3]
        for y in range(y0 - ROW_STEP, y_top, -ROW_STEP):
            cands = _runs(m[y], xlo, xhi)
            if not cands:
                break
            near = [r for r in cands if abs((r[0] + r[1]) / 2 - prev) <= tol]
            if not near:
                break
            b = min(near, key=lambda r: abs((r[0] + r[1]) / 2 - prev))
            out.append((y, b[0], b[1], (b[0] + b[1]) / 2))
            prev = out[-1][3]
        return out

    track = []
    for y0, a, b in seeds:
        t = trace(y0, a, b)
        if len(t) > len(track):
            track = t

    if len(track) < 8:
        return GuideInfo(False, mask=m if debug else None)

    ys = np.array([t[0] for t in track], float)
    xs = np.array([t[3] for t in track], float)
    near = xs[: max(1, len(xs) // 4)].mean()
    far = xs[-max(1, len(xs) // 4):].mean()
    if len(xs) >= 10:
        coef = np.polyfit(ys, xs, 2)
        curl = float(coef[0] * (ys.max() - ys.min()) ** 2) / w
    else:
        curl = 0.0
    width_near = float(np.mean([t[2] - t[1] + 1 for t in track[: max(1, len(track) // 4)]]))
    return GuideInfo(
        ok=True,
        offset=float(near / w - 0.5),
        bend=float((far - near) / w),
        curl=curl,
        length=float(ys.max() - ys.min()),
        width=width_near,
        rows=len(track),
        pts=[(int(t[3]), int(t[0]), int(t[2] - t[1] + 1)) for t in track],
        mask=m if debug else None,
    )


def overlay(img: np.ndarray, info: GuideInfo) -> np.ndarray:
    out = _fit(img).copy()
    h, w = out.shape[:2]
    if info.ok:
        for x, y, wd in info.pts:
            cv2.circle(out, (x, y), 2, (0, 0, 255), -1)
        cv2.line(out, (w // 2, int(h * Y_HI)), (w // 2, int(h * Y_LO)), (255, 0, 0), 1)
    cv2.rectangle(out, (int(w * X_LO), int(h * Y_LO)), (int(w * X_HI), int(h * Y_HI)), (0, 255, 0), 1)
    cv2.putText(out, f"guide ok={int(info.ok)} off={info.offset:+.3f} bend={info.bend:+.3f} "
                     f"curl={info.curl:+.2f} len={info.length:.0f} wid={info.width:.0f}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return out
