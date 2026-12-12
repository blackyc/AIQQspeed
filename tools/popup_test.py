"""弹窗干扰实测：在游戏上方盖一个置顶窗口，验证
1) game_capture 画面是否被污染（预期：不污染，只采游戏窗口表面）
2) 守卫是否报 occluded / not_foreground（预期：报）

    python -m tools.popup_test
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from qqracing.game import window
from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.guard import CaptureGuard
from qqracing.vision.obs import ObsGrabber

OUT = Path(__file__).resolve().parent.parent / "data" / "frames"


def show_popup(ms: int = 2500) -> None:
    import tkinter as tk

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.geometry("700x460+500+250")
    root.configure(bg="#ff2020")
    tk.Label(root, text="模拟弹窗 POPUP", font=("Microsoft YaHei", 28),
             bg="#ff2020", fg="white").pack(expand=True)
    root.after(ms, root.destroy)
    root.mainloop()


def main() -> None:
    enable_dpi_awareness()
    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("游戏未运行")
    window.focus(hwnd)
    time.sleep(0.8)
    guard = CaptureGuard(hwnd=hwnd, require_foreground=True)
    g = ObsGrabber(backend="vcam", size=(1280, 800))
    OUT.mkdir(parents=True, exist_ok=True)

    before = after = None
    reasons_before: set[str] = set()
    reasons_after: set[str] = set()
    n_before = n_after = 0

    try:
        # 阶段1：干净
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 2.0:
            fr = g.grab()
            h = guard.check(fr)
            reasons_before |= set(h.reasons)
            before = fr.image
            n_before += 1

        # 阶段2：弹窗
        th = threading.Thread(target=show_popup, args=(2600,), daemon=True)
        th.start()
        time.sleep(0.7)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.6:
            fr = g.grab()
            h = guard.check(fr)
            reasons_after |= set(h.reasons)
            after = fr.image
            n_after += 1
        th.join(timeout=4)
    finally:
        g.close()

    cv2.imwrite(str(OUT / "popup_before.png"), before)
    cv2.imwrite(str(OUT / "popup_after.png"), after)
    diff = float(cv2.absdiff(before, after).mean())
    print(f"弹窗前 {n_before} 帧 异常={sorted(reasons_before) or '无'}")
    print(f"弹窗中 {n_after} 帧 异常={sorted(reasons_after) or '无'}")
    print(f"画面差异 {diff:.2f}（0=画面未被弹窗污染）")
    print("结论:", "画面干净（game_capture 只采游戏窗口）+ 守卫已报警" if diff < 3 and reasons_after
          else ("画面被污染" if diff >= 3 else "守卫未报警，需调规则"))


if __name__ == "__main__":
    main()
