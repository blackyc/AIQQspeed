"""开一局 + 等 GO + 跑内存扫描，定位速度字段。"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qqracing.bridge.client import Bridge

b = Bridge()
b.connect()
print("focus", b.focus(), "admin", b.info()["is_admin"])
b.release()
b.click(65, 25)
print("clicked start, waiting for GO...")
time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 11.0)
b.shot("data/captures/scan_go.png")
r = b.call(cmd="task", task="mem_scan", params={"accel_s": 2.5, "v1_lo": -2, "v1_hi": 80, "v2_lo": 60, "v2_hi": 900, "top": 30})[0]
print(json.dumps({k: v for k, v in r.items() if k != "top"}, ensure_ascii=False))
for e in r.get("top", []):
    print(e)
b.release()
b.close()
