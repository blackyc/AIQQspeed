"""速度表数字识别（纯视觉，不需要内存/OCR 引擎）。

为什么之前判"读不到"是错的：
HUD 右下角的速度是**大号白色数字**（约 90×36 px），位置固定、字体固定。
失败的尝试多半是把整帧丢给 Windows OCR、或去读指针角度（指针被 UI 遮挡且刻度非线性）。
这里用最笨但最稳的办法：固定区域 -> 白色阈值 -> 连通域切字 -> 归一化模板匹配。

模板用聚类自举：`tools/build_speed_templates.py` 从演示帧里聚出字形，人工标一次，
之后对任意帧稳定出数，不需要再标。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# 1280x800 原生化下的固定区域（含 3 位数字，左右各留一点余量）
ROI = (1100, 698, 1210, 748)  # x1, y1, x2, y2
GLYPH = (20, 28)  # 归一化尺寸 (w, h)
WHITE = dict(s_max=60, v_min=185)

TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "data" / "models" / "speed_digits.npz"


@dataclass
class SpeedRead:
    value: int | None
    digits: list[str]
    conf: float
    boxes: list[tuple[int, int, int, int]]


def _fit(img: np.ndarray) -> np.ndarray:
    if img.shape[0] == 800 and img.shape[1] == 1280:
        return img
    return cv2.resize(img, (1280, 800), interpolation=cv2.INTER_AREA)


def crop_roi(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    x1, y1, x2, y2 = ROI
    return img[y1:y2, x1:x2], (x1, y1)


def glyph_mask(roi: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    m = ((s <= WHITE["s_max"]) & (v >= WHITE["v_min"])).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return m


def segment(roi: np.ndarray, min_h: int = 20) -> list[tuple[int, int, int, int]]:
    """返回按 x 排序的字形框 (x, y, w, h)，只取高度足够的（排除 KM/H 等小字）。"""
    m = glyph_mask(roi)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h >= min_h and area >= 60 and w >= 4:
            boxes.append((int(x), int(y), int(w), int(h)))
    boxes.sort(key=lambda b: b[0])
    return boxes


def normalize(roi: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """取字形**二值掩码**并归一化到固定尺寸：只用笔画形状，不受底光影响。"""
    x, y, w, h = box
    pad = 2
    sub = roi[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    m = ((s <= WHITE["s_max"]) & (v >= WHITE["v_min"])).astype(np.float32)
    return cv2.resize(m, GLYPH, interpolation=cv2.INTER_AREA)


def load_templates(path: Path | None = None) -> tuple[list[str], np.ndarray]:
    p = path or TEMPLATE_PATH
    if not p.exists():
        raise FileNotFoundError(f"缺少模板 {p}，先运行 tools/build_speed_templates.py")
    z = np.load(p, allow_pickle=True)
    return [str(x) for x in z["labels"]], z["templates"].astype(np.float32)


def _score(a: np.ndarray, t: np.ndarray) -> float:
    """归一化互相关，越小越像（0=完全一致）。"""
    a0 = a - a.mean()
    t0 = t - t.mean()
    den = float(np.sqrt((a0 * a0).sum() * (t0 * t0).sum()))
    if den < 1e-8:
        return 1.0
    return float(1.0 - (a0 * t0).sum() / den)


def read_speed(img: np.ndarray, templates: tuple[list[str], np.ndarray] | None = None) -> SpeedRead:
    img = _fit(img)
    roi, _ = crop_roi(img)
    boxes = segment(roi)
    # 速度数字是最大的一组：按高度筛，取最右侧 3 个（不足则用全部）
    if len(boxes) >= 3:
        boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:3]
        boxes.sort(key=lambda b: b[0])
    if not boxes:
        return SpeedRead(None, [], 0.0, [])
    if templates is None:
        try:
            templates = load_templates()
        except FileNotFoundError:
            return SpeedRead(None, [], 0.0, boxes)
    labels, tpl = templates
    out, confs = [], []
    for b in boxes:
        g = normalize(roi, b)
        scores = [_score(g, t) for t in tpl]
        i = int(np.argmin(scores))
        out.append(labels[i])
        confs.append(1.0 - scores[i])
    try:
        value = int("".join(out))
    except ValueError:
        value = None
    return SpeedRead(value, out, float(np.mean(confs)) if confs else 0.0, boxes)
