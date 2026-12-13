"""HUD「道路前方地图」特征提取。

面板位置固定（1280×800）：右侧半透明圆角矩形，内部一条白色折线 = 前方路形，
折角就是下一个弯。输出给控制器用的三个量：

  turn       : -1 左弯 / 0 直道 / +1 右弯（按折线远端相对近端的横向方向）
  strength   : 弯的横向跨度（归一化到面板宽），越大越急
  near_x     : 折线近端的横向位置（归一化 -0.5..0.5），可作自车横向偏差的近似
  reach      : 折线纵向总长（归一化面板高），越短说明离弯越近/视野被挡

白色折线是面板里最亮的结构，用「亮度 + 低饱和」阈值即可稳定取出；
世界画面透过来是半透明灰，亮度明显更低。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# 面板 ROI（含少量余量；内部只取线本身）
ROI = (1012, 205, 1282, 468)
WHITE_V, WHITE_S = 162, 55
MIN_PIXELS = 60


@dataclass
class MapFeatures:
    ok: bool
    turn: int = 0
    strength: float = 0.0
    near_x: float = 0.0
    reach: float = 0.0
    pts: list[tuple[int, int]] = field(default_factory=list)
    mask: np.ndarray | None = None

    def as_dict(self) -> dict:
        return {"ok": self.ok, "turn": self.turn, "strength": round(self.strength, 3),
                "near_x": round(self.near_x, 3), "reach": round(self.reach, 3)}


def _fit(img: np.ndarray) -> np.ndarray:
    if img.shape[:2] == (800, 1280):
        return img
    return cv2.resize(img, (1280, 800), interpolation=cv2.INTER_AREA)


def mask_white(roi: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    m = (((v >= WHITE_V) & (s <= WHITE_S)) | (v >= 205)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return m


def _main_component(m: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros_like(m)
    # 取"最长"的块（对角线长度），而不是面积最大——线细但长
    best, best_len = None, -1
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 25:
            continue
        length = float(np.hypot(w, h))
        if length > best_len:
            best, best_len = i, length
    if best is None:
        return np.zeros_like(m)
    return np.where(lab == best, 255, 0).astype(np.uint8)


def polyline(m: np.ndarray, step: int = 3) -> list[tuple[int, int]]:
    """沿行取中心，得到自下而上的折线（面板坐标系）。"""
    pts = []
    ys = list(range(m.shape[0] - 1, -1, -step))
    for y in ys:
        idx = np.flatnonzero(m[y] > 0)
        if idx.size == 0:
            continue
        pts.append((int(idx.mean()), int(y)))
    return pts


def analyze(img: np.ndarray, debug: bool = False) -> MapFeatures:
    img = _fit(img)
    x1, y1, x2, y2 = ROI
    roi = img[y1:y2, x1:x2]
    m = mask_white(roi)
    m = _main_component(m)
    if int((m > 0).sum()) < MIN_PIXELS:
        return MapFeatures(False, mask=m if debug else None)

    pts = polyline(m)
    if len(pts) < 6:
        return MapFeatures(False, mask=m if debug else None)

    H, W = m.shape
    xs = np.array([p[0] for p in pts], float)
    ys = np.array([p[1] for p in pts], float)
    near_x = (xs[:3].mean() / W) - 0.5
    far_x = (xs[-3:].mean() / W) - 0.5
    dx = far_x - near_x
    reach = float((ys.max() - ys.min()) / H)

    # 折线出现明显横向偏移 -> 弯；方向由"远端在近端哪一侧"决定
    strength = abs(dx)
    turn = 0
    if strength > 0.10:
        turn = 1 if dx > 0 else -1
    return MapFeatures(True, turn=turn, strength=float(strength), near_x=float(near_x),
                       reach=reach, pts=pts, mask=m if debug else None)


def overlay(img: np.ndarray, f: MapFeatures) -> np.ndarray:
    out = _fit(img).copy()
    x1, y1, x2, y2 = ROI
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 1)
    if f.ok:
        for px, py in f.pts:
            cv2.circle(out, (x1 + px, y1 + py), 1, (0, 0, 255), -1)
    txt = f"map ok={int(f.ok)} turn={f.turn:+d} str={f.strength:.2f} reach={f.reach:.2f} near={f.near_x:+.2f}"
    cv2.putText(out, txt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    return out
