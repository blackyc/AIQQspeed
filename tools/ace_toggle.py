"""ACE 反作弊文件开关（可逆）。

之前为绕过 ACE 把 20 个驱动/可执行文件改名成 `*.off`，游戏启动时报
「游戏文件缺失或损坏 ... ACE-CORE.sys」。本工具负责来回切换：

    python -m tools.ace_toggle status   # 列出当前被禁用的文件
    python -m tools.ace_toggle on       # 还原（去掉 .off 后缀）
    python -m tools.ace_toggle off      # 禁用（追加 .off 后缀）

只做重命名，不删除任何文件；每次操作写 manifest 到 data/ace_toggle.json。
"""
from __future__ import annotations

import fnmatch
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MANIFEST = DATA / "ace_toggle.json"

GAMES = [
    Path(r"E:\QQ飞车马车单机\QQ飞车 最新熔炉系列 单机版 已修复紫钻训练场+影子挑战\QQ飞车单机版"),
]

# 需要被切换的文件名模式（ACE 驱动/服务/SGuard/监控进程）
PATTERNS = ["ACE-*", "ace-*", "SGuard*.exe", "QQSpeedMonitor.exe"]


def matched(name: str) -> bool:
    base = name[:-4] if name.endswith(".off") else name
    return any(fnmatch.fnmatch(base.lower(), p.lower()) for p in PATTERNS)


def collect(game: Path, want_off: bool) -> list[Path]:
    """want_off=True -> 当前处于 .off（已禁用）的文件；False -> 当前生效的文件。"""
    if want_off:
        return [p for p in game.rglob("*.off") if p.is_file() and matched(p.name)]
    return [p for p in game.rglob("*")
            if p.is_file() and matched(p.name) and not p.name.endswith(".off")]


def apply(game: Path, enable_ace: bool, dry: bool) -> list[dict]:
    """enable_ace=True 还原（去 .off）；False 禁用（加 .off）。"""
    ops = []
    for p in collect(game, want_off=enable_ace):
        if enable_ace:
            target = p.with_name(p.name[: -len(".off")])
        else:
            target = p.with_name(p.name + ".off")
        if target.exists():
            ops.append({"from": str(p), "to": str(target), "skipped": "目标已存在"})
            continue
        ops.append({"from": str(p), "to": str(target), "skipped": None})
        if not dry:
            p.rename(target)
    return ops


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    dry = "--dry" in sys.argv
    if cmd == "status":
        for g in GAMES:
            print(f"# {g}")
            print(f"  已禁用(*.off): {len(collect(g, True))}")
            for p in sorted(collect(g, True)):
                print(f"    {p.relative_to(g)}")
        return
    if cmd not in ("on", "off"):
        sys.exit(__doc__)

    enable = cmd == "on"
    report = {"time": datetime.now().isoformat(timespec="seconds"),
              "action": "enable_ace" if enable else "disable_ace", "games": []}
    for g in GAMES:
        if not g.exists():
            print(f"跳过（不存在）: {g}")
            continue
        ops = apply(g, enable, dry)
        ok = sum(1 for o in ops if not o["skipped"])
        print(f"{'[dry] ' if dry else ''}{g.name}: {ok} 个文件{'还原' if enable else '禁用'}")
        for o in ops:
            if o["skipped"]:
                print(f"  ! 跳过 {Path(o['from']).name}: {o['skipped']}")
        report["games"].append({"path": str(g), "ops": ops})

    if not dry:
        DATA.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"manifest -> {MANIFEST}")


if __name__ == "__main__":
    main()
