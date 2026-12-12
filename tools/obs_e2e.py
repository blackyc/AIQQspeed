"""OBS 采集端到端验证：采集 -> 预处理 -> 模拟推理 -> 记录，另含录制/回放链路。

    python -m tools.obs_e2e loop    --secs 10            # 60fps 采集管线压测
    python -m tools.obs_e2e record  --secs 8             # 录制 mkv 并校验
    python -m tools.obs_e2e replay  <mkv>                # 回放解码压测（复盘用）
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from qqracing.vision.obs import ObsGrabber, ObsLink

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FRAMES = DATA / "frames"


def dummy_infer(small: np.ndarray) -> dict:
    """占位推理：真实模型（YOLO/CNN）就位前，用等开销的 cv2 算子估预算。"""
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    return {"edge_density": float((edges > 0).mean())}


def cmd_loop(secs: float, size: int, log: bool) -> None:
    with ObsLink() as link:
        g = ObsGrabber(backend="vcam", size=(1280, 720), link=link)
        FRAMES.mkdir(parents=True, exist_ok=True)
        out = (DATA / "obs_loop.jsonl").open("w", encoding="utf-8") if log else None
        t_grab, t_pre, t_inf, ts = [], [], [], []
        n = 0
        t0 = time.perf_counter()
        try:
            while time.perf_counter() - t0 < secs:
                a = time.perf_counter()
                fr = g.grab()
                b = time.perf_counter()
                small = cv2.resize(fr.image, (size, size * fr.image.shape[0] // fr.image.shape[1]),
                                   interpolation=cv2.INTER_AREA)
                c = time.perf_counter()
                res = dummy_infer(small)
                d = time.perf_counter()
                t_grab.append((b - a) * 1000)
                t_pre.append((c - b) * 1000)
                t_inf.append((d - c) * 1000)
                ts.append(fr.t)
                n += 1
                if out:
                    out.write(json.dumps({"i": fr.index, "t": round(fr.t, 4),
                                          "shape": list(fr.image.shape), **res}) + "\n")
                if n % 60 == 0:
                    cv2.imwrite(str(FRAMES / "obs_loop_last.png"), fr.image)
        finally:
            if out:
                out.close()
            g.close()

    el = time.perf_counter() - t0
    g_, p_, i_ = (np.array(t_grab), np.array(t_pre), np.array(t_inf))
    dts = np.diff(np.array(ts)) * 1000 if len(ts) > 1 else np.array([0.0])
    print(f"时长          : {el:.1f}s   帧数 {n}   平均 {n / el:.1f} fps")
    print(f"帧间隔        : 平均 {dts.mean():.2f} ms  p95 {np.percentile(dts, 95):.2f} ms  "
          f"抖动(σ) {dts.std():.2f} ms")
    print(f"grab 阻塞     : {g_.mean():.2f} ms  (等 OBS 出帧，非开销)")
    print(f"预处理 resize : {p_.mean():.2f} ms")
    print(f"占位推理      : {i_.mean():.2f} ms")
    print(f"真实预算      : 每帧 16.7 ms - 预处理 {p_.mean():.2f} ms ≈ "
          f"{16.7 - p_.mean():.1f} ms 留给模型")


def cmd_record(secs: float) -> None:
    with ObsLink() as link:
        before = set(p.name for p in Path(link.client.get_record_directory().record_directory).glob("*.mkv"))
        link.start_record()
        print(f"录制中 {secs:.0f}s ...")
        time.sleep(secs)
        path, tc = link.stop_record()
        print(f"输出          : {path}")
        print(f"时长码        : {tc}")
        p = Path(path)
        if p.exists():
            print(f"文件大小      : {p.stat().st_size / 1024 / 1024:.1f} MB")
        else:
            new = set(x.name for x in p.parent.glob("*.mkv")) - before
            print(f"目录新增      : {new}")


def cmd_replay(mkv: str, max_frames: int = 600) -> None:
    cap = cv2.VideoCapture(mkv)
    if not cap.isOpened():
        print(f"无法打开 {mkv}（缺 FFmpeg 解码器？装 PyAV 备选）")
        return
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"分辨率        : {w}x{h}   标称 {fps:.2f} fps   帧数 {total}  "
          f"时长 {total / max(fps, 1):.1f}s")
    t0 = time.perf_counter()
    n = 0
    while n < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        n += 1
    el = time.perf_counter() - t0
    cap.release()
    print(f"解码          : {n} 帧 / {el:.2f}s = {n / el:.1f} fps"
          f"{'  (已达测试上限)' if n >= max_frames else '  (到文件尾)'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("loop"); p1.add_argument("--secs", type=float, default=10); p1.add_argument("--size", type=int, default=640); p1.add_argument("--no-log", action="store_true")
    p2 = sub.add_parser("record"); p2.add_argument("--secs", type=float, default=8)
    p3 = sub.add_parser("replay"); p3.add_argument("path"); p3.add_argument("--max", type=int, default=600)
    a = ap.parse_args()
    if a.cmd == "loop":
        cmd_loop(a.secs, a.size, not a.no_log)
    elif a.cmd == "record":
        cmd_record(a.secs)
    else:
        cmd_replay(a.path, a.max)


if __name__ == "__main__":
    main()
