"""车辆自身状态评估（隐藏状态）：只看路面掩码，估计"我在路的哪个位置"。

输出 4 个标量（给策略网络当额外输入，训练/推理同源）：
    offset_near  近端中心相对画面中线（-0.5~0.5，负=偏左）
    heading      远近中心差（前方路往哪拐，归一化）
    width        近端路宽（占画宽），路越窄说明越贴边/越偏
    vis          掩码可信度（0~1，太低说明视野里没路/不在赛道上）

思路：在掩码自身包围盒内逐行取(左边界,右边界) -> 中心线 -> 近端取底部 25%，远端取顶部 33%。
"""
from __future__ import annotations

import numpy as np


def road_state(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape[:2]
    m = mask > 0
    rows = np.nonzero(m.any(axis=1))[0]
    if len(rows) < 10:
        return np.zeros(4, np.float32)
    y0, y1 = int(rows.min()), int(rows.max())
    centers, widths, ys = [], [], []
    for y in range(y0, y1 + 1, 2):
        cols = np.nonzero(m[y])[0]
        if len(cols) < 8:
            continue
        left, right = float(cols.min()), float(cols.max())
        wd = right - left
        if wd < 0.04 * w or wd > 0.95 * w:
            continue
        centers.append((left + right) / 2.0)
        widths.append(wd)
        ys.append(y)
    n = len(centers)
    if n < 6:
        return np.zeros(4, np.float32)

    c = np.asarray(centers)
    wd = np.asarray(widths)
    y = np.asarray(ys)
    k = max(2, n // 4)
    near = slice(n - k, n)
    far = slice(0, max(2, n // 3))
    c_near = float(np.median(c[near]))
    c_far = float(np.median(c[far]))
    w_near = float(np.median(wd[near])) / w
    dy = max(20.0, float(np.median(y[near]) - np.median(y[far])))

    offset = c_near / w - 0.5
    heading = (c_far - c_near) / w * (60.0 / dy)
    vis = min(1.0, n / 60.0)
    return np.array([np.clip(offset, -0.5, 0.5), np.clip(heading, -0.5, 0.5),
                     np.clip(w_near, 0, 1.5), vis], np.float32)


if __name__ == "__main__":
    import cv2

    m = np.zeros((270, 480), np.uint8)
    cv2.fillPoly(m, [np.array([[200, 100], [320, 100], [460, 270], [20, 270]], np.int32)], 1)
    print("synthetic state:", road_state(m))
