"""一键验证：游戏当前是否还能被普通只读访问（ACE 是否已失效）。

用例：把 ACE 目录改名后启动游戏，跑这个脚本。
- 能枚举模块 + 读到 MZ 头 -> ACE 不在了，用户态只读可用
- OpenProcess 成功但 RPM err=5 -> ACE 仍在
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psutil

from qqracing.bridge.client import Bridge


def main() -> int:
    pid = None
    for p in psutil.process_iter(["pid", "name"]):
        if (p.info["name"] or "").lower() == "gameapp.exe":
            pid, name = p.info["pid"], p.info["name"]
            break
    else:
        print("GAME: NOT RUNNING")
        return 2
    print(f"GAME: pid={pid} {name}")

    with Bridge() as b:
        r = b.call(cmd="task", task="mem_probe")
    info = r[0]["info"]
    print(f"opened={info.get('open_vm_read')} err={info.get('winerr')} regions={info.get('regions')}")
    if not info.get("open_vm_read"):
        print("RESULT: ACE 仍拦截（OpenProcess 失败）")
        return 1

    base = info.get("module_base")
    head = info.get("head_hex")
    print(f"module_base={base} head={head}")
    if head and head.startswith("4d5a"):
        print("RESULT: PASS —— 普通只读可用，ACE 已失效")
        return 0
    print("RESULT: BLOCKED —— 句柄拿到但读不到（ACE 驱动仍在过滤）")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
