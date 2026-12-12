"""OBS 采集自适配：让「游戏采集」源与画布严格 1:1 对齐，消除缩放/偏移/黑边。

    python -m tools.obs_fit            # 自动：画布=客户区尺寸，源 scale=1 贴左上
    python -m tools.obs_fit --size 1280x800   # 固定画布
    python -m tools.obs_fit --check    # 只报告不对齐项，不修改

解决的历史问题：
- OBS UI 里拖动/缩放后 scale 残留（如 0.7407 + positionX=-71）→ 画面缩在角落带黑边
- 画布与客户区不一致 → 虚拟摄像头输出被二次缩放
- 切换分辨率后不重设 → 黑边 / 拉伸变形
"""
from __future__ import annotations

import sys
import time

from qqracing.game import window
from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.obs import ObsGrabber, ObsLink

SCENE = "场景"
SRC = "游戏采集"
MIN_SIDE = 16


def target_size(fixed: tuple[int, int] | None = None) -> tuple[int, int]:
    if fixed:
        return fixed
    enable_dpi_awareness()
    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("找不到游戏窗口")
    b = window.client_box(hwnd)
    w = max(MIN_SIDE, b.width // 2 * 2)   # 强制偶数，编码器友好
    h = max(MIN_SIDE, b.height // 2 * 2)
    return w, h


def pick_source(cl) -> int:
    """选「游戏采集」源的 itemId：优先已绑定 GameApp 且启用的那个。"""
    best = None
    for it in cl.client.get_scene_item_list(SCENE).scene_items:
        name = it.get("sourceName")
        if name != SRC:
            continue
        try:
            s = cl.client.get_input_settings(name).input_settings
        except Exception:  # noqa: BLE001
            s = {}
        w = str(s.get("window", ""))
        if "gameapp" in w.lower() and (best is None or it.get("sceneItemEnabled")):
            best = it["sceneItemId"]
    if best is None:
        for it in cl.client.get_scene_item_list(SCENE).scene_items:
            if it.get("sourceName") == SRC:
                best = it["sceneItemId"]
    return best


def stop_outputs(cl) -> None:
    try:
        if cl.client.get_virtual_cam_status().output_active:
            cl.client.stop_virtual_cam()
            time.sleep(0.8)
    except Exception:  # noqa: BLE001
        pass
    try:
        if cl.client.get_record_status().output_active:
            cl.client.stop_record()
            time.sleep(0.8)
    except Exception:  # noqa: BLE001
        pass


def report(cl, sid: int) -> dict:
    v = cl.client.get_video_settings()
    t = cl.client.get_scene_item_transform(SCENE, sid).scene_item_transform
    return {
        "canvas": [v.base_width, v.base_height],
        "out": [v.output_width, v.output_height],
        "source": [t.get("sourceWidth"), t.get("sourceHeight")],
        "scaled": [round(t.get("width") or 0), round(t.get("height") or 0)],
        "scale": [round(t.get("scaleX") or 0, 4), round(t.get("scaleY") or 0, 4)],
        "pos": [t.get("positionX"), t.get("positionY")],
        "aligned": (abs((t.get("scaleX") or 0) - 1) < 1e-3 and abs((t.get("positionX") or 0)) < 1
                    and abs((t.get("positionY") or 0)) < 1
                    and abs((t.get("sourceWidth") or 0) - v.base_width) < 2
                    and abs((t.get("sourceHeight") or 0) - v.base_height) < 2),
    }


def cmd_fit(cl, fixed: tuple[int, int] | None) -> None:
    w, h = target_size(fixed)
    sid = pick_source(cl)
    if sid is None:
        raise SystemExit("场景里没有「游戏采集」源")
    stop_outputs(cl)
    cl.client.set_video_settings(60, 1, w, h, w, h)
    cl.client.set_scene_item_transform(SCENE, sid, {
        "positionX": 0.0, "positionY": 0.0, "scaleX": 1.0, "scaleY": 1.0,
        "cropLeft": 0, "cropTop": 0, "cropRight": 0, "cropBottom": 0,
        "boundsType": "OBS_BOUNDS_NONE", "alignment": 5,
    })
    for it in cl.client.get_scene_item_list(SCENE).scene_items:
        on = it["sceneItemId"] == sid
        cl.client.set_scene_item_enabled(SCENE, it["sceneItemId"], on)
    time.sleep(1.2)
    cl.client.start_virtual_cam()
    time.sleep(2.0)
    print(f"画布 -> {w}x{h} @60，源 itemId={sid} scale=1 pos=0,0，其它源已隐藏")
    print(report(cl, sid))

    # 抓帧自检
    g = ObsGrabber(backend="vcam", size=(w, h), link=cl)
    try:
        f = g.grab()
        for _ in range(3):
            f = g.grab()
            time.sleep(0.15)
    finally:
        g.close()
    img = f.image
    # 检查四边是否有黑边（各取 4px 边框带）
    band = 4
    edges = {
        "top": float(img[:band].mean()), "bottom": float(img[-band:].mean()),
        "left": float(img[:, :band].mean()), "right": float(img[:, -band:].mean()),
    }
    print(f"帧 {img.shape} mean={img.mean():.1f} 边带亮度 {edges}")
    dark = [k for k, v in edges.items() if v < 2.0]
    print("黑边:", dark or "无")
    import cv2
    from pathlib import Path
    p = Path(__file__).resolve().parent.parent / "data" / "frames" / "obs_fit.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img)
    print("已保存", p)


def main() -> None:
    fixed = None
    args = sys.argv[1:]
    if "--size" in args:
        fixed = tuple(int(x) for x in args[args.index("--size") + 1].lower().split("x"))  # type: ignore[assignment]
    with ObsLink() as cl:
        sid = pick_source(cl)
        if sid is None:
            raise SystemExit("场景里没有「游戏采集」源")
        if "--check" in args:
            d = report(cl, sid)
            print(d)
            print("状态:", "已对齐" if d["aligned"] else "未对齐（跑 obs_fit 修正）")
            return
        cmd_fit(cl, fixed)


if __name__ == "__main__":
    main()
