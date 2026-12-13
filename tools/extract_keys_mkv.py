"""从游戏内置录像（OBS 录制）里提取逐帧按键 —— 60fps 级别的真值标签。

录像左下角有一块按键面板：两行八键
    第 1 行: Shift  W  ↑  R
    第 2 行: Ctrl   ←  ↓  →
按下时该键会变成青色高亮。用"位置 + 青色占比"判定，比模板匹配稳。

用法：
    python -m tools.extract_keys_mkv --video "C:/Users/tabe/Videos/xxx.mkv" \
        --out data/demos/kb_<name>/keys.jsonl [--video-out]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# 面板搜索区（1280x800 原生）
PANEL = (25, 470, 330, 650)
ORDER = [["SHIFT", "W", "UP", "R"], ["CTRL", "LEFT", "DOWN", "RIGHT"]]

# 实测标定的 8 个按键中心（1280x800 原生；录像回放布局固定）
CENTERS = {
    "SHIFT": (77, 540),
    "W": (165, 533),
    "UP": (221, 534),
    "R": (276, 540),
    "CTRL": (65, 588),
    "LEFT": (162, 588),
    "DOWN": (221, 588),
    "RIGHT": (276, 590),
}
HALF = (9, 7)  # 采样半宽/半高

OUT_ROOT = Path(__file__).resolve().parent.parent / "data" / "demos"


def find_keys(img: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
    """固定标定位置：回放界面的按键面板不会移动，自动检测反而更脆。"""
    hx, hy = HALF
    return [(k, (cx - hx, cy - hy, 2 * hx, 2 * hy)) for k, (cx, cy) in CENTERS.items()]


def _find_keys_auto(img: np.ndarray) -> list[tuple[str, tuple[int, int, int, int]]]:
    x1, y1, x2, y2 = PANEL
    roi = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    m = (((s < 55) & (v > 140)) | ((s > 70) & (v > 120))).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if 38 <= w <= 80 and 28 <= h <= 60 and area > 700:
            boxes.append((int(cent[i][0]), int(cent[i][1]), int(x), int(y), int(w), int(h)))
    if len(boxes) < 6:
        return []
    boxes.sort(key=lambda b: (0 if b[1] < (PANEL[3] - PANEL[1]) / 2 else 1, b[0]))
    out = []
    for i, b in enumerate(boxes[:8]):
        row, col = divmod(i, 4)
        out.append((ORDER[row][col], (b[2] + x1, b[3] + y1, b[4], b[5])))
    return out


def is_pressed(img: np.ndarray, box: tuple[int, int, int, int]) -> tuple[bool, float]:
    x, y, w, h = box
    pad_x, pad_y = int(w * 0.22), int(h * 0.22)
    sub = img[y + pad_y : y + h - pad_y, x + pad_x : x + w - pad_x]
    if sub.size == 0:
        return False, 0.0
    b, g, r = sub[:, :, 0].mean(), sub[:, :, 1].mean(), sub[:, :, 2].mean()
    cyanness = float((b + g) / 2 - r)  # 按下的键是青色：蓝绿明显高于红
    return bool(cyanness > 30), cyanness


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--video-out", action="store_true", help="同时导出裁剪后的游戏画面（无按键面板）")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    name = Path(a.video).stem.replace(" ", "_").replace("-", "").replace(":", "")
    out_dir = OUT_ROOT / f"kb_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(a.out) if a.out else out_dir / "keys.jsonl"

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    print(f"{a.video}\n{fps:.2f} fps, {total} 帧")

    boxes = []
    rows = []
    i = 0
    miss = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.max_frames and i >= a.max_frames:
            break
        if not boxes or i % 120 == 0:  # 每 2s 重定位一次面板（回放缩放/分辨率可能变）
            b = find_keys(frame)
            if b:
                boxes = b
        if not boxes:
            miss += 1
            i += 1
            continue
        keys = []
        for kname, box in boxes:
            pressed, _ = is_pressed(frame, box)
            if pressed:
                keys.append(kname)
        rows.append({"t": round(i / fps, 4), "keys": keys})
        if a.video_out:
            cv2.imwrite(str(out_dir / f"{i:05d}.jpg"), frame[:470], [cv2.IMWRITE_JPEG_QUALITY, 85])
        i += 1

    cap.release()
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    duty: dict[str, int] = {}
    for r in rows:
        for k in r["keys"]:
            duty[k] = duty.get(k, 0) + 1
    n = max(1, len(rows))
    print(f"提取 {len(rows)} 帧，面板定位失败 {miss} 帧")
    print("占空比:", {k: round(v / n, 3) for k, v in sorted(duty.items(), key=lambda x: -x[1])})
    print(f"写入 {out_path}")


if __name__ == "__main__":
    main()
