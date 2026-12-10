"""用提权桥做一次受控探路：房间截图 -> 点开始 -> 按油门 -> 连续抓帧。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qqracing.bridge.client import Bridge

DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 18.0
KEYS = [k.strip().upper() for k in (sys.argv[2] if len(sys.argv) > 2 else "UP").split(",") if k.strip()]
PRESS_AT = float(sys.argv[3]) if len(sys.argv) > 3 else 2.5
FPS = float(sys.argv[4]) if len(sys.argv) > 4 else 8.0

OUT = Path(__file__).resolve().parent.parent / "data" / "captures" / time.strftime("probe_%H%M%S")
OUT.mkdir(parents=True, exist_ok=True)

b = Bridge()
b.connect()
print("admin:", b.info()["is_admin"], "focus:", b.focus())
time.sleep(0.4)
b.shot(str(OUT / "000_room.png"))
b.click(65, 25)  # 开始游戏
time.sleep(0.4)
b.clear_stop()
t0 = time.monotonic()
i = 0
pressed = False
try:
    while time.monotonic() - t0 < DUR:
        el = time.monotonic() - t0
        if not pressed and el >= PRESS_AT:
            print("keys ->", b.keys(KEYS))
            pressed = True
        b.shot(str(OUT / f"{i:03d}_t{el:05.2f}.png"))
        i += 1
        time.sleep(max(0, 1.0 / FPS - 0.02))
finally:
    b.release()
    b.close()
print("frames", i, "dir", OUT)
