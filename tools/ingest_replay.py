"""把「内置回放录像（MKV）」灌成标准演示数据集，60fps 真值标签。

产物（与 record_demo 完全同构，下游不用改）：
    data/demos/<name>/demo.jsonl   每帧 t / f / rs / 7 个动作
    data/demos/<name>/frames/*.jpg 图像（默认 640x400，够 320x180 网络用）
    data/demos/<name>/meta.json   来源、原始 fps、圈速、动作占空比

为什么这么做：回放画面左下角有按键面板，是**唯一能拿到 60fps 动作真值**的通道；
实况比赛没有面板，人工标注只能到 20Hz，而且全是"平滑过的"控制。

    python -m tools.ingest_replay --video "C:/Users/tabe/Videos/xxx.mkv" \
        --name ref_3097 --lap 30.97 --save-hz 60 --size 640x400
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from qqracing.vision.keypanel import calibrate, read_keys

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "data" / "demos"

# 面板键名 -> 数据集动作名（面板上没有 E/氮气，见文档：氮气只能从 N2O 条反推）
KEY2ACT = {"UP": "accel", "DOWN": "brake", "LEFT": "left", "RIGHT": "right",
           "SHIFT": "drift", "W": "nitro", "CTRL": "item"}
ACTIONS = ["accel", "nitro", "brake", "left", "right", "drift", "item"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--name", required=True, help="数据集目录名，如 ref_3097")
    ap.add_argument("--lap", type=float, default=None, help="该录像的官方圈速（秒），仅写进 meta 用")
    ap.add_argument("--save-hz", type=float, default=60.0, help="存图频率（标签始终 60fps）")
    ap.add_argument("--size", default="640x400")
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    w, h = (int(x) for x in a.size.lower().split("x"))
    out = DEMOS / a.name
    if out.exists():
        if not a.overwrite:
            raise SystemExit(f"{out} 已存在，加 --overwrite 覆盖")
        shutil.rmtree(out)
    (out / "frames").mkdir(parents=True)

    # 先按这段视频自己的色彩分布标定按键阈值（写死阈值会在偏蓝的录像上全线误判）
    thr = calibrate(a.video)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    step = max(1, round(fps / a.save_hz))
    rows, duty, miss, i, n = [], {k: 0 for k in ACTIONS}, 0, 0, 0
    act_times: list[float] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        keys = read_keys(frame, thr)
        if not keys and i == 0:
            miss += 1
        act = {v: int(k in keys) for k, v in KEY2ACT.items()}
        for k in act:
            act[k] = act.get(k, 0)
        for k, v in act.items():
            duty[k] += v
        if any(act.values()):
            act_times.append(i / fps)
        if i % step == 0:
            fn = f"{n:06d}_{i / fps:07.2f}.jpg"
            small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA) if (w, h) != (frame.shape[1], frame.shape[0]) else frame
            cv2.imwrite(str(out / "frames" / fn), small, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            rows.append({"t": round(i / fps, 3), "f": fn, "rs": 0.0, **act})
            n += 1
        i += 1
    cap.release()

    # 比赛段判定：用「有按键活动的时段」而不是 race_score —— 回放里 race_score 恒 1.0，没有区分力。
    # 给了 --lap 就用圈速截断（结尾录像里玩家常继续按住键，不截会把结算段当训练样本）。
    if act_times:
        t0 = min(act_times)
        t_lo, t_hi = t0 - 0.3, (t0 + a.lap + 0.3) if a.lap else (max(act_times) + 0.3)
        for r in rows:
            r["rs"] = 1.0 if t_lo <= r["t"] <= t_hi else 0.0
    race_n = sum(1 for r in rows if r["rs"] > 0)

    (out / "demo.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    total = max(1, i)
    (out / "meta.json").write_text(json.dumps({
        "run_id": a.name, "source_video": str(a.video), "src_fps": fps,
        "hz": a.save_hz, "hz_declared": a.save_hz, "hz_measured": round(rows.__len__() / (rows[-1]["t"] - rows[0]["t"]), 2) if len(rows) > 1 else None,
        "size": [w, h], "frames": n, "race_frames": race_n, "src_frames": i, "duration_s": round(total / fps, 2),
        "lap_s": a.lap, "actions": ACTIONS,
        "duty": {k: round(v / total, 3) for k, v in duty.items()},
        "note": "回放录像灌入。标签=面板高亮(60fps)；E/氮气 不在面板上，nitro 列仅代表 W 小喷",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{n} 帧 -> {out}  (源 {i} 帧 @{fps:.2f}fps)")
    print("占空比:", {k: round(v / total, 3) for k, v in duty.items() if v})


if __name__ == "__main__":
    main()
