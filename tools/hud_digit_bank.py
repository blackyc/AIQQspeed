"""从 HUD 录像里自举「数字字形库」，不需要人工标号。

为什么能免标号：右上角「时间」是一个时钟，从 00'00'00 开始每帧 +1 厘秒。
在 60fps 连续帧上，最后一位（厘秒个位）严格按 0,1,2,...,9 循环 ——
所以「某个字形第一次出现的时间顺序」就等于它的数值。

产物：
    data/models/hud_digits.npz   labels(10) + templates(10,20,16)
    data/tmp/hud_digits_sheet.png  字形对照表（人工确认一眼）

    python -m tools.hud_digit_bank --video "C:/Users/tabe/Videos/2026-12-13 13-56-07.mkv"
    python -m tools.hud_digit_bank --video ... --check 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_NPZ = ROOT / "data" / "models" / "hud_digits.npz"
OUT_SHEET = ROOT / "data" / "tmp" / "hud_digits_sheet.png"

# 计时器文字行区域（1280x800）：实况三行(时间/最佳/个人记录)与回放一行都在这个范围内
ROW_REGION = (1080, 0, 1280, 130)
GLYPH = (16, 20)          # 归一化 (w, h)
WHITE = dict(s_max=80, v_min=170)
H_RANGE = (17, 24)        # 字号高度范围（回放/实况实测均 20px）


def glyph_boxes(img: np.ndarray, region=ROW_REGION) -> list[tuple[int, int, int, int]]:
    x1, y1, x2, y2 = region
    roi = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    m = ((s <= WHITE["s_max"]) & (v >= WHITE["v_min"])).astype(np.uint8) * 255
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if H_RANGE[0] <= h <= H_RANGE[1] and 3 <= w <= 34 and area >= 60:
            out.append((int(x + x1), int(y + y1), int(w), int(h)))
    return out


def glyph_patch(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    sub = img[y:y + h, x:x + w]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    m = ((s <= WHITE["s_max"]) & (v >= WHITE["v_min"])).astype(np.float32)
    return cv2.resize(m, GLYPH, interpolation=cv2.INTER_AREA)


def rows_of(boxes: list[tuple[int, int, int, int]]) -> list[list[tuple[int, int, int, int]]]:
    """按 y 分组（同一行 y 差 < 6px），组内按 x 排序，只保留 >=6 个字的行。"""
    boxes = sorted(boxes, key=lambda b: b[1])
    rows: list[list[tuple[int, int, int, int]]] = []
    for b in boxes:
        if rows and abs(b[1] - rows[-1][0][1]) < 8:
            rows[-1].append(b)
        else:
            rows.append([b])
    return [sorted(r, key=lambda b: b[0]) for r in rows if len(r) >= 6]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--max-frames", type=int, default=1200, help="取前 N 帧（60fps 下 1200=20s）")
    ap.add_argument("--check", type=int, default=0, help="打印前 N 帧的逐帧读数做一致性检查")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    patches, slots = [], []      # slots: (row_idx, slot_idx_from_right)
    i = 0
    while i < a.max_frames:
        ok, img = cap.read()
        if not ok:
            break
        i += 1
        rows = rows_of(glyph_boxes(img))
        if not rows or len(rows[0]) != 6:      # 必须正好 6 位，缺字会让位次错乱
            continue
        row = rows[0]                       # 最上面一行 = 时间
        for k, b in enumerate(row):
            patches.append(glyph_patch(img, b))
            # 用「最右侧」定位厘秒个位：比 slot 序号稳（漏检一个字不会错位）
            slots.append((i, int(b[0] == row[-1][0])))
    cap.release()
    if len(patches) < 200:
        raise SystemExit(f"字形太少（{len(patches)}），检查 ROW_REGION/视频内容")

    X = np.stack(patches).reshape(len(patches), -1).astype(np.float32)
    k = 10
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
    _, lab, centers = cv2.kmeans(X, k, None, crit, 6, cv2.KMEANS_PP_CENTERS)

    # 自标号：只看「厘秒个位」这一列，按首次出现时间排序 => 0..9（时钟从 00'00'00 开始）
    first = {}
    for (frame_i, is_last), c in zip(slots, lab.ravel()):
        if is_last and c not in first:
            first[c] = frame_i
    missing = [c for c in range(k) if c not in first]
    if missing:
        raise SystemExit(f"这些簇没在厘秒个位出现过：{missing}（视频开头不是 00'00'00？）")
    order = sorted(first, key=lambda c: first[c])
    label_of = {c: str(d) for d, c in enumerate(order)}

    tpl = np.stack([centers[c].reshape(GLYPH[1], GLYPH[0]) for c in order]).astype(np.float32)
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_NPZ, labels=np.array([str(d) for d in range(k)]), templates=tpl)
    print(f"字形库 -> {OUT_NPZ}  ({len(patches)} 个字形样本，{k} 类)")

    # 对照表（一眼看对不对）
    OUT_SHEET.parent.mkdir(parents=True, exist_ok=True)
    cell = 48
    sheet = np.zeros((cell * 2, cell * k, 3), np.uint8)
    for d in range(k):
        g = (tpl[d] * 255).astype(np.uint8)
        g = cv2.resize(g, (cell - 4, cell - 4), interpolation=cv2.INTER_NEAREST)
        g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        sheet[2:cell - 2, d * cell + 2: d * cell + cell - 2] = g
        cv2.putText(sheet, str(d), (d * cell + 16, cell + 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)
    cv2.imwrite(str(OUT_SHEET), sheet)
    print(f"对照表 -> {OUT_SHEET}")

    if a.check:
        # 逐帧读数：必须是严格单调 + 每帧 +1 厘秒
        cap = cv2.VideoCapture(a.video)
        vals = []
        for _ in range(a.check):
            ok, img = cap.read()
            if not ok:
                break
            rows = rows_of(glyph_boxes(img))
            if not rows:
                vals.append(None)
                continue
            digits = []
            for b in rows[0]:
                g = glyph_patch(img, b).reshape(1, -1)
                j = int(np.argmin(((tpl.reshape(k, -1) - g) ** 2).sum(1)))
                digits.append(str(j))
            s = "".join(digits)
            if len(s) == 6:
                vals.append(int(s[0:2]) * 60 + int(s[2:4]) + int(s[4:6]) / 100.0)
            else:
                vals.append(None)
        cap.release()
        print("逐帧读数:", [None if v is None else round(v, 2) for v in vals])
        d = np.diff([v for v in vals if v is not None])
        print("Δ 中位 %.4f  最大 %.4f  负值 %d" % (np.median(d), d.max(), (d < 0).sum()))


if __name__ == "__main__":
    main()
