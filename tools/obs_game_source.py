"""OBS 游戏采集源绑定 / 验证。

    python -m tools.obs_game_source list    # 列出 game_capture 可选窗口
    python -m tools.obs_game_source bind    # 自动绑定含 GameApp.exe 的窗口
    python -m tools.obs_game_source check   # 抓帧验证（尺寸/亮度/黑屏判定）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from qqracing.vision.obs import ObsGrabber, ObsLink

SRC = "游戏采集"
EXE = "gameapp.exe"
OUT = Path(__file__).resolve().parent.parent / "data" / "frames"


def cmd_list(cl) -> list[str]:
    r = cl.client.get_input_properties_list_property_items(SRC, "window")
    items = r.property_items if hasattr(r, "property_items") else r
    names = []
    for it in items:
        n = it.get("itemName") if isinstance(it, dict) else str(it)
        names.append(n)
        print(f"  {n}")
    return names


def cmd_bind(cl) -> str | None:
    names = cmd_list(cl)
    hit = [n for n in names if EXE in n.lower()]
    if not hit:
        print(f"未找到含 {EXE} 的窗口——游戏没启动？")
        return None
    target = hit[0]
    # 格式 class:title:exe
    parts = target.split(":")
    settings = {"capture_mode": "window", "window": target}
    if len(parts) >= 3:
        settings.update({"capture_mode": "window"})
    cl.client.set_input_settings(SRC, settings, True)
    time.sleep(1.0)
    print(f"已绑定 {SRC} -> {target}")
    return target


def cmd_check(cl, source: str | None = None) -> dict:
    g = ObsGrabber(backend="screenshot", size=(1280, 800), fmt="jpeg", quality=90,
                   source=source or SRC, link=cl)
    try:
        frames = []
        for _ in range(10):
            frames.append(g.grab())
            time.sleep(0.1)
    finally:
        g.close()
    img = frames[-1].image
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "game_capture.png"
    cv2.imwrite(str(p), img)
    info = {
        "shape": list(img.shape),
        "mean": round(float(img.mean()), 1),
        "dark_ratio": round(float((img.max(axis=2) < 10).mean()), 3),
        "frames": len(frames),
        "saved": str(p),
    }
    if info["mean"] < 3 or info["dark_ratio"] > 0.97:
        info["verdict"] = "黑屏（hook 失败）"
    else:
        info["verdict"] = "OK"
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return info


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    with ObsLink() as cl:
        print(f"场景 {cl.current_scene()} | 源 {cl.sources()}")
        if cmd == "list":
            cmd_list(cl)
        elif cmd == "bind":
            cmd_bind(cl)
            cmd_check(cl)
        elif cmd == "check":
            cmd_check(cl, sys.argv[2] if len(sys.argv) > 2 else None)


if __name__ == "__main__":
    main()
