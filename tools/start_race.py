"""探路：切前台 -> 点“开始游戏” -> 倒计时后按住油门 -> 连续抓帧（仅离线单机）。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.click import click
from qqracing.controller.keyboard import KeyboardController, SafetyAbort
from qqracing.game import window
from qqracing.vision.capture import Grabber, enable_dpi_awareness, save

enable_dpi_awareness()
DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 18.0
KEYS = [k.strip().upper() for k in (sys.argv[2] if len(sys.argv) > 2 else "UP").split(",") if k.strip()]
PRESS_AT = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0

OUT = Path(__file__).resolve().parent.parent / "data" / "captures" / time.strftime("run_%H%M%S")
OUT.mkdir(parents=True, exist_ok=True)

hwnd = window.find_window()
assert hwnd, "找不到游戏窗口"
print("focus:", window.focus(hwnd), "fg:", window.is_foreground(hwnd))
time.sleep(0.4)

kb = KeyboardController()
g = Grabber(hwnd)

save(g.grab(), str(OUT / "000_room.png"))
box = window.client_box(hwnd)
click(box.left + 65, box.top + 25)  # 开始游戏按钮（客户区坐标）
time.sleep(0.5)

kb.clear_stop()
t0 = time.monotonic()
i = 0
pressed = False
try:
    while time.monotonic() - t0 < DUR:
        kb.check_safety(hwnd)
        el = time.monotonic() - t0
        if not pressed and el >= PRESS_AT:
            kb.set_keys(KEYS)
            pressed = True
        f = g.grab()
        save(f, str(OUT / f"{i:03d}_t{el:05.2f}.png"))
        i += 1
        time.sleep(0.12)
except SafetyAbort as e:
    print("ABORT:", e)
finally:
    kb.release_all()
    g.close()
print("frames", i, "dir", OUT)
