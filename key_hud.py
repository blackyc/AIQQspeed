"""模型按键实时可视化：读 data/state/keys.json（evolve 每次推理写入）。

为什么不用 key_overlay：它靠 pynput 全局键盘钩子，看不到 SendInput 注入的键。
这里直接显示"模型自己输出的概率和按键"，与注入无关。

    python key_hud.py                 # 图形悬浮窗（置顶、可拖动）
    python key_hud.py --console       # 纯命令行
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "data" / "state" / "keys.json"

LABELS = [
    ("UP", "↑ 油门"),
    ("W", "W 喷气"),
    ("DOWN", "↓ 刹车"),
    ("LEFT", "← 左"),
    ("RIGHT", "→ 右"),
    ("SHIFT", "Shift 漂移"),
    ("CTRL", "Ctrl 道具"),
]
ACTIONS = ["accel", "nitro", "brake", "left", "right", "drift", "item"]


def read_state() -> dict | None:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def run_console() -> None:
    print("模型按键（Ctrl+C 退出）  每 0.1s 刷新\n")
    try:
        while True:
            s = read_state()
            if not s:
                print("等待 data/state/keys.json ...", end="\r")
                time.sleep(0.3)
                continue
            bars = []
            for (key, name), p in zip(LABELS, s["prob"]):
                n = int(round(p * 8))
                mark = "●" if key in s["keys"] else "○"
                bars.append(f"{mark} {name:<10}{'█' * n + '·' * (8 - n)} {p:4.2f}")
            print("   ".join(bars[:4]))
            print("   ".join(bars[4:]) + f"    t={s.get('t_race', 0):5.1f}s   ", end="\r")
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()


def run_gui() -> None:
    import tkinter as tk

    BG, FG, ACTIVE = "#101418", "#8fa3b8", "#00c896"
    root = tk.Tk()
    root.title("模型按键")
    root.attributes("-topmost", True)
    root.configure(bg=BG)
    root.overrideredirect(True)
    root.geometry("+40+40")

    frame = tk.Frame(root, bg=BG, padx=10, pady=8)
    frame.pack()
    rows = []
    for i, (key, name) in enumerate(LABELS):
        lab = tk.Label(frame, text=name, font=("Microsoft YaHei", 12, "bold"),
                       bg="#1e222a", fg=FG, width=12, pady=4, padx=6)
        bar = tk.Canvas(frame, width=110, height=16, bg="#1e222a", highlightthickness=0)
        canvas_bar = bar.create_rectangle(0, 0, 0, 16, fill=ACTIVE, width=0)
        val = tk.Label(frame, text="0.00", font=("Consolas", 10), bg=BG, fg=FG, width=5)
        lab.grid(row=i // 2, column=(i % 2) * 3, padx=3, pady=3, sticky="w")
        bar.grid(row=i // 2, column=(i % 2) * 3 + 1, padx=3, pady=3)
        val.grid(row=i // 2, column=(i % 2) * 3 + 2, padx=3, pady=3)
        rows.append((key, lab, bar, canvas_bar, val))

    tip = tk.Label(frame, text="拖动可移动 · 双击关闭", font=("Microsoft YaHei", 9), bg=BG, fg="#5a6878")
    tip.grid(row=4, column=0, columnspan=6, pady=(4, 0))

    def drag(e):
        root.geometry(f"+{e.x_root - 20}+{e.y_root - 10}")

    frame.bind("<B1-Motion>", drag)
    root.bind("<Double-Button-1>", lambda e: root.destroy())

    def tick():
        s = read_state()
        for i, (key, lab, bar, rect, val) in enumerate(rows):
            p = float(s["prob"][i]) if s else 0.0
            on = s is not None and key in s["keys"]
            lab.configure(bg=ACTIVE if on else "#1e222a", fg="#ffffff" if on else FG)
            val.configure(text=f"{p:.2f}", fg=ACTIVE if on else "#4d5b6b")
            bar.coords(rect, 0, 0, int(110 * p), 16)
        root.after(50, tick)

    tick()
    root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", action="store_true")
    a = ap.parse_args()
    if a.console:
        run_console()
    else:
        run_gui()


if __name__ == "__main__":
    main()
