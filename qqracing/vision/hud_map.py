"""HUD「道路前方地图」提取：把画面上那条白线变成可用几何。

位置（1280×800 原生化，固定）：右侧面板，白线 = 前方道路中心线，
面板底部的白色标记 = 自车位置。由此可直接得到：
  - 前方曲率（左/右、缓/急）
  - 自车相对路中心的横向偏移
  - 白线长度（≈前方可见距离，可作弯道临近判据）

这条通道比"分割 3D 路面"稳得多：线是纯白细线，背景是半透明面板。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# 面板搜索区域（x1,y1,x2,y2）——留足余量，内部再按白线自动裁剪
SEARCH = (1000, 150, 1280, 460)
MIN_RUN = 2


@dataclass
class MapInfo:
    ok: bool
    pts: list[tuple[int, int]] = field(default_factory=list)  # 自下而上 (x, y)
    bottom_x: float = 0.0  # 自车标记的 x（未找到则用底端线中心）
    offset: float = 0.0  # 近端线中心 - 自车 x（像素）
    bend: float = 0.0  # 远端 x - 近端 x（像素，>0 表示前方向右）
    curl: float = 0.0  # 二阶差分：弯的"急"程度
    length: float = 0.0  # 白线在画面上的纵向长度（px）
    width_hint: float = 0.0  # 白线在靠下一段的横向跨度（px）


def _fit(img: np.ndarray) -> np.ndarray:
    if img.shape[0] == 800 and img.shape[1] == 1280:
        return img
    return cv2.resize(img, (1280, 800), interpolation=cv2.INTER_AREA)


def white_mask(roi: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    m = ((s <= 45) & (v >= 170)).astype(np.uint8) * 255
    # 细线：轻微闭运算连断点，别用大核，否则会把自车标记并进线里
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return m


def _components(mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """把掩码拆成「细长线」与「自车标记」。

    道路线：高度 >= 15 且宽度 <= 26 的连通块（可能被切段，全部并起来）
    自车标记：靠近底部、宽 >= 10 且高 <= 34 的块
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    line = np.zeros_like(mask)
    marker = None
    H = mask.shape[0]
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 8:
            continue
        thin = h >= 15 and w <= 26
        if thin:
            line[lab == i] = 255
        elif y > H * 0.55 and w >= 10 and h <= 34:
            marker = (int(x), int(y), int(w), int(h))
    return line, marker


def _polyline(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """对线掩码逐行取中心，返回 (y, center, x1, x2)，自下而上。"""
    out = []
    for y in range(mask.shape[0] - 1, -1, -1):
        idx = np.flatnonzero(mask[y] > 0)
        if idx.size < MIN_RUN:
            continue
        out.append((y, int(idx.mean()), int(idx.min()), int(idx.max())))
    return out


def analyze(img: np.ndarray, min_rows: int = 10) -> MapInfo:
    img = _fit(img)
    x1, y1, x2, y2 = SEARCH
    roi = img[y1:y2, x1:x2]
    mask = white_mask(roi)
    line, marker = _components(mask)
    pts = _polyline(line)
    if len(pts) < min_rows:
        return MapInfo(False)

    ys = np.array([p[0] for p in pts], float)
    xs = np.array([p[1] for p in pts], float)
    n = len(pts)
    near = xs[: max(1, n // 5)].mean()
    far = xs[-max(1, n // 5) :].mean()
    if marker:
        bottom_x = marker[0] + marker[2] / 2.0
    else:
        bottom_x = float(xs[0])
    if n >= 8:
        coef = np.polyfit(ys, xs, 2)
        curl = float(coef[0] * (ys.max() - ys.min()) ** 2)
    else:
        curl = 0.0
    wid = float(np.max([p[3] - p[2] for p in pts]))
    return MapInfo(
        ok=True,
        pts=[(int(p[1] + x1), int(p[0] + y1)) for p in pts],
        bottom_x=bottom_x + x1,
        offset=float(near - bottom_x),
        bend=float(far - near),
        curl=curl,
        length=float(ys.max() - ys.min()) + 1.0,
        width_hint=wid,
    )


def overlay(img: np.ndarray, info: MapInfo) -> np.ndarray:
    out = _fit(img).copy()
    if info.ok:
        for x, y in info.pts:
            cv2.circle(out, (x, y), 1, (0, 0, 255), -1)
        cv2.line(out, (int(info.bottom_x), SEARCH[3] - 10), (int(info.bottom_x + info.offset), SEARCH[1] + 20), (255, 0, 0), 1)
    cv2.putText(out, f"map ok={int(info.ok)} off={info.offset:+.1f} bend={info.bend:+.1f} curl={info.curl:+.1f} len={info.length:.0f}",
                (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.rectangle(out, (SEARCH[0], SEARCH[1]), (SEARCH[2], SEARCH[3]), (0, 255, 0), 1)
    return out


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        im = cv2.imread(p)
        info = analyze(im)
        print(p, json.dumps({"ok": info.ok, "off": round(info.offset, 1), "bend": round(info.bend, 1),
                             "curl": round(info.curl, 1), "len": round(info.length), "pts": len(info.pts)}))
        cv2.imwrite(p.replace(".jpg", "_map.png").replace(".png", "_map.png"), overlay(im, info))
