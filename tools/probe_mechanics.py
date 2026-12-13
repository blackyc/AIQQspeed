"""机制探针：按脚本执行按键序列，逐帧读速度（HUD 数字），对比不同按键组合的力学差异。

用途：
  - 验证绑定别名是否等价（Q vs Shift、E vs Ctrl）
  - 验证"同时按两个绑定键"是否有额外收益
  - 量化漂移/喷气的速度保持率

脚本格式：`--script "UP:2500,UP+Q:600,UP:1000"`（段名:毫秒，段内按键用 + 连接）
输出：逐帧 csv（t, 速度）+ 关键时刻帧 + 汇总（各段的速度曲线）

用法示例：
  python -m tools.probe_mechanics --script "UP:3000" --tag baseline
  python -m tools.probe_mechanics --script "UP:2500,UP+Q:600,UP:1500" --tag q_drift
  python -m tools.probe_mechanics --script "UP:2500,UP+SHIFT:600,UP:1500" --tag shift_drift
  python -m tools.probe_mechanics --script "UP:2500,UP+Q+SHIFT:600,UP:1500" --tag both_drift
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent


def parse_script(s: str) -> list[tuple[list[str], float]]:
    out = []
    for seg in s.split(","):
        seg = seg.strip()
        if not seg:
            continue
        name, ms = seg.rsplit(":", 1)
        keys = [k.strip().upper() for k in name.split("+") if k.strip()]
        out.append((keys, float(ms) / 1000.0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--auto-start", action="store_true", help="在房间点开始游戏")
    ap.add_argument("--wait-go", type=float, default=25.0)
    ap.add_argument("--post", type=float, default=1.5, help="脚本结束后继续记录的秒数")
    a = ap.parse_args()

    from qqracing.bridge.client import Bridge
    from qqracing.game import window
    from qqracing.vision.capture import enable_dpi_awareness
    from qqracing.vision.speed_ocr import load_templates, read_speed

    enable_dpi_awareness()
    tpl = load_templates()
    segs = parse_script(a.script)
    total = sum(d for _, d in segs) + a.post

    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("游戏未运行")
    window.focus(hwnd)
    time.sleep(0.4)

    b = Bridge()
    b.connect()
    b.clear_stop()
    b.release()
    if a.auto_start:
        from qqracing.race import BTN_START

        b.click(*BTN_START)
        print("已点开始，等待比赛/GO ...")

    # 等 GO：一直踩油门，速度 >5 即开始
    t_end = time.monotonic() + a.wait_go
    go = None
    while time.monotonic() < t_end:
        b.keys(["UP"])
        img, _ = b.grab(scale=1.0)
        v = read_speed(img, tpl).value or 0
        if v > 5:
            go = time.monotonic()
            print(f"GO：速度 {v}")
            break
        time.sleep(0.05)
    if go is None:
        print("[警告] 未检测到起步，直接开始")

    out_dir = ROOT / "data" / "mech" / f"{time.strftime('%H%M%S')}_{a.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.monotonic()
    seg_i = 0
    seg_start = t0
    seg_log = []
    next_frame = 0.0

    def apply(idx: int) -> list[str]:
        return segs[idx][0] if idx < len(segs) else []

    b.keys(apply(0))
    while time.monotonic() - t0 < total:
        now = time.monotonic()
        if seg_i < len(segs) and now - seg_start >= segs[seg_i][1]:
            seg_log.append({"seg": seg_i, "keys": segs[seg_i][0], "dur": round(now - seg_start, 3)})
            seg_i += 1
            seg_start = now
            b.keys(apply(seg_i))
        img, _ = b.grab(scale=1.0)
        v = read_speed(img, tpl).value
        t = now - t0
        rows.append({"t": round(t, 3), "v": v, "seg": seg_i, "keys": "+".join(apply(seg_i))})
        if t >= next_frame:
            cv2.imwrite(str(out_dir / f"{int(t*1000):06d}_{v if v is not None else 'x'}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 78])
            next_frame += 0.5
       
    b.release()
    b.close()

    # 汇总：每段末端速度 / 段内最低速度
    sum_lines = []
    for i, (keys, dur) in enumerate(segs):
        vs = [r["v"] for r in rows if r["seg"] == i and r["v"] is not None]
        if vs:
            sum_lines.append({"seg": i, "keys": keys, "n": len(vs), "v_first": vs[0], "v_last": vs[-1],
                              "v_min": min(vs), "v_max": max(vs)})
    (out_dir / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"tag": a.tag, "script": a.script, "segs": sum_lines},
                                                     ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[{a.tag}] {a.script}")
    for s in sum_lines:
        print(f"  段{s['seg']} {'+'.join(s['keys']):16s} {s['v_first']:>4} → {s['v_last']:>4} (min {s['v_min']:>3})")
    print(f"输出 {out_dir}")


if __name__ == "__main__":
    main()
