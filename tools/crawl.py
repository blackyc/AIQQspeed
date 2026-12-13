"""低速爬行跑圈 v0：只求完整跑完一圈，不求快。

控制律（刻意简单，先验证"能不能不撞墙"）：
  油门：速度 < 目标就踩，超过就松（脉冲控速）
  转向：看右侧「道路前方地图」的折线方向；无信号时保持上一次指令 250ms
  漂移：暂不用
  安全：速度长时间为 0 且画面几乎不变 -> 判定卡墙，R 复位（最多 2 次）

用法：
  python -m tools.crawl --target 90 --secs 90 --auto-start --capture data/tmp/crawl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=90.0, help="目标速度 km/h")
    ap.add_argument("--secs", type=float, default=90.0)
    ap.add_argument("--auto-start", action="store_true")
    ap.add_argument("--wait-go", type=float, default=25.0)
    ap.add_argument("--strength", type=float, default=0.10, help="弯的判定阈值")
    ap.add_argument("--hold-ms", type=float, default=250.0)
    ap.add_argument("--capture", default=None)
    a = ap.parse_args()

    from qqracing.bridge.client import Bridge
    from qqracing.game import window
    from qqracing.vision.capture import enable_dpi_awareness
    from qqracing.vision.road_map import analyze as map_analyze
    from qqracing.vision.speed_ocr import load_templates, read_speed

    enable_dpi_awareness()
    tpl = load_templates()
    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("游戏未运行")
    window.focus(hwnd)
    time.sleep(0.3)

    b = Bridge()
    b.connect()
    b.clear_stop()
    b.release()
    if a.auto_start:
        from qqracing.race import BTN_START

        b.click(*BTN_START)
        print("已点开始 ...")

    # 等 GO
    t_end = time.monotonic() + a.wait_go
    while time.monotonic() < t_end:
        b.keys(["UP"])
        img, _ = b.grab(scale=1.0)
        if (read_speed(img, tpl).value or 0) > 5:
            print("GO")
            break
        time.sleep(0.05)

    cap_dir = ROOT / a.capture if a.capture else None
    if cap_dir:
        cap_dir.mkdir(parents=True, exist_ok=True)
    logs = []
    last_dir = None
    last_dir_t = 0.0
    stuck = 0
    resets = 0
    t0 = time.monotonic()
    next_cap = 0.0
    try:
        while time.monotonic() - t0 < a.secs:
            img, t = b.grab(scale=1.0)
            v = read_speed(img, tpl).value
            feat = map_analyze(img)
            now = time.monotonic()

            keys = []
            if v is None or v < a.target:
                keys.append("UP")
            if feat.ok and feat.strength >= a.strength and feat.turn != 0:
                last_dir = "RIGHT" if feat.turn > 0 else "LEFT"
                last_dir_t = now
            if last_dir and now - last_dir_t <= a.hold_ms / 1000.0:
                keys.append(last_dir)

            b.keys(keys)
            logs.append({"t": round(now - t0, 3), "v": v, "turn": feat.turn,
                         "str": round(feat.strength, 2), "keys": keys})
            if cap_dir and now - t0 >= next_cap:
                cv2.imwrite(str(cap_dir / f"{int((now - t0) * 1000):06d}_{v if v is not None else 'x'}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 75])
                next_cap += 1.0
            # 卡墙判定：连续 2.5s 速度 < 8
            if v is not None and v < 8:
                stuck += 1
            else:
                stuck = 0
            if stuck > 50 and resets < 2:
                print(f"卡墙 -> R（第 {resets + 1} 次）")
                b.tap("R", 0.08)
                resets += 1
                stuck = 0
                time.sleep(1.0)
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("[中断]")
    finally:
        b.release()
        b.shot(str(ROOT / "data" / "tmp" / "crawl_end.png"))
        b.close()

    out = ROOT / "data" / "logs" / f"crawl_{time.strftime('%H%M%S')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in logs), encoding="utf-8")
    vs = [r["v"] for r in logs if r["v"] is not None]
    print(f"跑 {len(logs)} 帧 | 速度 中位 {sorted(vs)[len(vs)//2] if vs else 0} max {max(vs) if vs else 0} | 复位 {resets} 次")
    print(f"日志 {out}")


if __name__ == "__main__":
    main()
