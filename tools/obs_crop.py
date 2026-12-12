"""把 OBS「显示器采集」裁剪+缩放到游戏客户区，画布同步为 1280x800。

目的：OBS 非提权时无法 game_capture（UIPI），改用 显示器采集 -> 裁剪 -> 虚拟摄像头，
Python 侧即可拿到 60fps 的纯游戏画面，无需管理员权限。

    python -m tools.obs_crop apply     # 应用裁剪 + 画布 1280x800
    python -m tools.obs_crop restore   # 还原原始 transform 与画布
    python -m tools.obs_crop verify    # 抓一帧看是否只有游戏画面
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2

from qqracing.game import window
from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.obs import ObsGrabber, ObsLink

BACKUP = Path(__file__).resolve().parent.parent / "data" / "obs_state_backup.json"
SCENE = "场景"
SRC = "显示器采集"
SCREEN_W, SCREEN_H = 2560, 1440   # 应用时按实际屏幕重算


def geometry() -> dict:
    """游戏客户区 -> 显示器采集源需要的 crop。"""
    enable_dpi_awareness()
    import ctypes
    u = ctypes.windll.user32
    sw, sh = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("找不到游戏窗口，先启动 QQ 飞车")
    b = window.client_box(hwnd)
    crop = {
        "left": max(0, b.left),
        "top": max(0, b.top),
        "right": max(0, sw - b.left - b.width),
        "bottom": max(0, sh - b.top - b.height),
    }
    return {"screen": [sw, sh], "client": [b.left, b.top, b.width, b.height], "crop": crop}


def cmd_apply(cl) -> None:
    g = geometry()
    l, t, w, h = g["client"]
    sid = cl.client.get_scene_item_id(SCENE, SRC).scene_item_id
    if not BACKUP.exists():
        v = cl.client.get_video_settings()
        tf = cl.client.get_scene_item_transform(SCENE, sid).scene_item_transform
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        BACKUP.write_text(json.dumps({
            "video": {"base": [v.base_width, v.base_height], "out": [v.output_width, v.output_height]},
            "hidden": {str(it["sceneItemId"]): bool(it.get("sceneItemEnabled"))
                       for it in cl.client.get_scene_item_list(SCENE).scene_items
                       if it["sceneItemId"] != sid},
            "transform": {k: tf.get(k) for k in ("positionX", "positionY", "scaleX", "scaleY",
                                                 "cropLeft", "cropTop", "cropRight", "cropBottom",
                                                 "boundsType", "boundsWidth", "boundsHeight", "alignment")},
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"原始状态已备份 -> {BACKUP}")

    # 改画布前必须停掉所有输出（虚拟摄像头/录制）
    try:
        if cl.client.get_virtual_cam_status().output_active:
            cl.client.stop_virtual_cam()
            time.sleep(1.0)
    except Exception:
        pass

    # 隐藏其它源（场景里有同名重复源，必须按 itemId 排除而不是按名字）
    hidden = {}
    for it in cl.client.get_scene_item_list(SCENE).scene_items:
        iid = it["sceneItemId"]
        if iid == sid:
            continue
        hidden[iid] = bool(it.get("sceneItemEnabled"))
        cl.client.set_scene_item_enabled(SCENE, iid, False)
    if hidden:
        print(f"已隐藏 {len(hidden)} 个其它源")

    cl.client.set_scene_item_transform(SCENE, sid, {
        "positionX": 0.0, "positionY": 0.0, "scaleX": 1.0, "scaleY": 1.0,
        "cropLeft": g["crop"]["left"], "cropTop": g["crop"]["top"],
        "cropRight": g["crop"]["right"], "cropBottom": g["crop"]["bottom"],
        "boundsType": "OBS_BOUNDS_NONE", "alignment": 5,
    })
    cl.client.set_video_settings(60, 1, w, h, w, h)
    time.sleep(1.0)
    v = cl.client.get_video_settings()
    print(f"画布 -> {v.base_width}x{v.base_height} @ {v.fps_numerator}fps")
    print(f"crop -> {g['crop']}  客户区 {g['client']}  屏幕 {g['screen']}")


def cmd_restore(cl) -> None:
    if not BACKUP.exists():
        raise SystemExit("没有备份")
    b = json.loads(BACKUP.read_text(encoding="utf-8"))
    sid = cl.client.get_scene_item_id(SCENE, SRC).scene_item_id
    cl.client.set_scene_item_transform(SCENE, sid, b["transform"])
    bw, bh = b["video"]["base"]
    ow, oh = b["video"]["out"]
    cl.client.set_video_settings(60, 1, bw, bh, ow, oh)
    for iid, was_on in (b.get("hidden") or {}).items():
        cl.client.set_scene_item_enabled(SCENE, int(iid), bool(was_on))
    print(f"已还原画布 {bw}x{bh}，transform 复位，源可见性恢复")


def cmd_verify(cl, backend: str = "screenshot") -> None:
    src = "场景" if backend == "screenshot" else None
    g = ObsGrabber(backend=backend, size=(1280, 800), link=cl, source=src)
    try:
        time.sleep(1.0)
        ts, f = [], None
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 3:
            t = time.perf_counter()
            f = g.grab()
            ts.append((time.perf_counter() - t) * 1000)
        el = time.perf_counter() - t0
    finally:
        g.close()
    import numpy as np
    a = np.array(ts)
    p = BACKUP.parent / "frames" / "obs_cropped.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), f.image)
    print(f"虚拟摄像头: {f.image.shape} mean={f.image.mean():.1f} "
          f"fps={len(ts)/el:.1f} read={a.mean():.2f}ms")
    print(f"已保存 {p}")
    if f.image.mean() < 3:
        print("!! 黑屏，检查显示器采集源是否可见 / 游戏是否被遮挡")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    with ObsLink() as cl:
        {"apply": lambda: cmd_apply(cl),
         "restore": lambda: cmd_restore(cl),
         "verify": lambda: cmd_verify(cl, sys.argv[2] if len(sys.argv) > 2 else "screenshot")}[cmd]()


if __name__ == "__main__":
    main()
