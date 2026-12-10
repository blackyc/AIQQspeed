"""HUD 实时读数：速度表指针角度 -> 速度（km/h），不依赖 OCR。

仪表盘在 1280x800 下位置固定（窗口无缩放），坐标一次标定即可。
挡位数字、静态刻度（100/200/300）会被角度掩码排除。
"""
from __future__ import annotations

import math

import numpy as np

CX, CY = 1152.0, 670.0
R_IN, R_OUT = 34.0, 88.0
BRIGHT = 185  # 指针为银白高亮

# 静态刻度标签所在角度（度，屏幕坐标：x 向右、y 向下），需要跳过
LABEL_ANGLES = [225.0, 268.0, 316.0]
LABEL_TOL = 9.0

# 标定：角度 -> 速度
ANG_0 = 180.0  # 0 km/h 指向左
ANG_300 = 316.0  # 300 km/h 指向右下


def _ray_score(gray: np.ndarray, deg: float) -> float:
    rad = math.radians(deg)
    dx, dy = math.cos(rad), math.sin(rad)
    rs = np.arange(R_IN, R_OUT, 1.0)
    xs = np.clip((CX + dx * rs).astype(int), 0, gray.shape[1] - 1)
    ys = np.clip((CY + dy * rs).astype(int), 0, gray.shape[0] - 1)
    v = gray[ys, xs].astype(np.float32)
    # 指针是有厚度的实线：命中比例比平均亮度更稳
    hit = float((v > BRIGHT).mean())
    return hit * 0.75 + float(v.mean()) / 255.0 * 0.25


def needle_angle(img: np.ndarray) -> tuple[float, float]:
    gray = img[:, :, 0] * 0.114 + img[:, :, 1] * 0.587 + img[:, :, 2] * 0.299
    gray = cv2_blur(gray)
    best, best_score = None, -1.0
    for deg in range(150, 361):
        d = float(deg % 360)
        if any(abs(((d - a + 180) % 360) - 180) < LABEL_TOL for a in LABEL_ANGLES):
            continue
        s = _ray_score(gray, d)
        if s > best_score:
            best, best_score = d, s
    return (best if best is not None else 0.0), best_score


def cv2_blur(gray: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(gray, (3, 3), 0)


def speed_of(angle: float) -> float:
    """线性映射：ANG_0 -> 0，ANG_300 -> 300。"""
    v = (angle - ANG_0) / (ANG_300 - ANG_0) * 300.0
    return max(0.0, min(320.0, v))


def read_speed(img: np.ndarray) -> tuple[float, float, float]:
    ang, score = needle_angle(img)
    return speed_of(ang), ang, score
