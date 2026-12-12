"""键盘注入探针：验证合成输入能否进入游戏，以及是否被 ACE / UIPI 拦掉。

两种模式：
    python -m tools.input_probe --mode direct   # 非提权 SendInput（预期被 UIPI 丢弃）
    python -m tools.input_probe --mode bridge   # 走提权桥（需先启动 start_bridge_admin.bat）

判定方式：按键前后各抓帧对比。diff≈0 = 输没进去；有明显差异 = 游戏接受了输入。
用左右方向键切地图（大厅里可逆、无副作用）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from qqracing.game import window
from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.obs import ObsGrabber

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "frames" / "input"


def game_alive() -> bool:
    r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq GameApp.exe", "/FO", "CSV", "/NH"],
                       capture_output=True, text=True)
    return "GameApp.exe" in r.stdout


def grab(g, n: int = 3) -> np.ndarray:
    img = None
    for _ in range(n):
        img = g.grab().image
        time.sleep(0.05)
    return img


def run(keys: list[str], hold: float, use_bridge: bool, gap: float = 0.45) -> dict:
    enable_dpi_awareness()
    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("游戏未运行")

    cfg = {
        "hwnd": hex(hwnd),
        "foreground_before": window.is_foreground(hwnd),
        "focused": window.focus(hwnd),
        "foreground_after_focus": window.is_foreground(hwnd),
    }

    g = ObsGrabber(backend="vcam", size=(1280, 800))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        # 噪声基线：不发键，只等同样时长，量大厅自身动画抖动
        n0 = grab(g)
        time.sleep(gap)
        n1 = grab(g)
        noise = float(cv2.absdiff(n0, n1).mean())

        before = grab(g)
        t0 = time.perf_counter()
        if use_bridge:
            from qqracing.bridge.client import Bridge

            with Bridge() as b:
                cfg["bridge"] = b.info()
                for k in keys:
                    b.tap(k, hold)
                    time.sleep(0.12)
        else:
            from qqracing.controller.keyboard import KeyboardController

            kb = KeyboardController()
            for k in keys:
                kb.tap(k, hold)
                time.sleep(0.12)
            kb.release_all()
        cfg["send_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        time.sleep(gap)
        after = grab(g)
    finally:
        g.close()

    diff = float(cv2.absdiff(before, after).mean())
    # 判据：远超噪声基线才算真的响应
    thr = max(1.5, noise * 3.0)
    cv2.imwrite(str(OUT / "before.png"), before)
    cv2.imwrite(str(OUT / "after.png"), after)
    cv2.imwrite(str(OUT / "diff.png"), cv2.absdiff(before, after) * 4)
    cfg.update({
        "keys": keys,
        "noise_baseline": round(noise, 3),
        "diff_with_input": round(diff, 3),
        "threshold": round(thr, 3),
        "ratio": round(diff / noise, 2) if noise > 0.01 else None,
        "game_alive": game_alive(),
        "landed": diff > thr,
    })
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["direct", "bridge"], default="direct")
    ap.add_argument("--keys", default="ESC")
    ap.add_argument("--hold", type=float, default=0.06)
    a = ap.parse_args()
    keys = [k.strip().upper() for k in a.keys.split(",") if k.strip()]
    r = run(keys, a.hold, a.mode == "bridge")
    print(json.dumps(r, ensure_ascii=False, indent=2))
    if r["landed"]:
        print("\n=> 输入生效：游戏画面响应了按键")
    else:
        print("\n=> 输入未生效：画面无变化（UIPI 丢弃 或 ACE 拦截 或 该键无绑定）")


if __name__ == "__main__":
    main()
