"""OBS 接入探针：验证 python -> OBS WebSocket -> 抓帧 链路。

用法：
    python -m tools.obs_probe info      # 连接信息、场景、录制状态
    python -m tools.obs_probe shot      # 抓一帧存 PNG
    python -m tools.obs_probe bench     # 抓 N 帧测延迟/fps
    python -m tools.obs_probe record    # 开始录制 5 秒后停止
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OBS_CFG = Path(os.environ["APPDATA"]) / "obs-studio/plugin_config/obs-websocket/config.json"
OUT = ROOT / "data" / "frames"


def ws_config() -> dict:
    if not OBS_CFG.exists():
        sys.exit(f"找不到 obs-websocket 配置: {OBS_CFG}")
    cfg = json.loads(OBS_CFG.read_text(encoding="utf-8"))
    if not cfg.get("server_enabled"):
        sys.exit(
            "OBS WebSocket 未启用。\n"
            "OBS -> 菜单 工具 -> WebSocket 服务器设置 -> 勾选『启用 WebSocket 服务器』-> 确定\n"
            f"（端口 {cfg.get('server_port')}，配置 {OBS_CFG}）"
        )
    return cfg


def connect(retries: int = 3, delay: float = 0.8):
    import obsws_python as obs

    cfg = ws_config()
    last = None
    for i in range(retries):
        try:
            return obs.ReqClient(
                host="127.0.0.1",
                port=cfg["server_port"],
                password=cfg["server_password"],
                timeout=5,
            )
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(delay)
    sys.exit(f"连接 OBS WebSocket 失败: {last}")


def cmd_info(cl) -> None:
    v = cl.get_version()
    print(f"OBS 版本      : {v.obs_version}  websocket {v.obs_web_socket_version}")
    print(f"平台          : {v.platform} / {v.platform_description}")
    print(f"RPC 版本      : {v.rpc_version}")
    try:
        prof = cl.get_profile_list().current_profile_name
        print(f"当前配置      : {prof}")
    except Exception:  # noqa: BLE001
        pass
    scene = cl.get_current_program_scene()
    print(f"当前场景      : {scene.current_program_scene_name}")
    names = [s["sceneName"] for s in cl.get_scene_list().scenes]
    print(f"场景列表      : {names}")
    st = cl.get_record_status()
    print(f"录制中        : {st.output_active}  时间 {st.output_timecode or '-'}")
    try:
        nv = cl.get_video_settings()
        print(f"画布          : {nv.base_width}x{nv.base_height} @ {nv.fps_numerator}/{nv.fps_denominator} fps")
        ov = cl.get_output_settings()
        print(f"输出          : {getattr(ov, 'output_width', '?')}x{getattr(ov, 'output_height', '?')}")
    except Exception:  # noqa: BLE001
        pass
    try:
        print(f"录制目录      : {cl.get_record_directory().record_directory}")
    except Exception:  # noqa: BLE001
        pass


def grab(cl, source: str | None = None, w: int = 1280, h: int = 720,
         fmt: str = "png", quality: int = -1) -> tuple[np.ndarray, float]:
    """抓一帧，返回 BGR 帧与耗时(ms)。"""
    src = source or cl.get_current_program_scene().current_program_scene_name
    t0 = time.perf_counter()
    resp = cl.get_source_screenshot(src, fmt, w, h, quality)
    dt = (time.perf_counter() - t0) * 1000
    raw = base64.b64decode(resp.image_data.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"{fmt} 解码失败")
    return img, dt


def cmd_shot(cl, source: str | None) -> None:
    img, dt = grab(cl, source)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "obs_probe.png"
    cv2.imwrite(str(p), img)
    print(f"帧尺寸        : {img.shape}  ({img.shape[1]}x{img.shape[0]})")
    print(f"抓帧耗时      : {dt:.1f} ms")
    print(f"亮度均值      : {img.mean():.1f}  非黑像素占比 {(img.max(axis=2) > 8).mean() * 100:.1f}%")
    print(f"已保存        : {p}")


def cmd_bench(cl, source: str | None, n: int) -> None:
    ts: list[float] = []
    for i in range(min(3, n)):  # 预热
        grab(cl, source)
    for _ in range(n):
        _, dt = grab(cl, source)
        ts.append(dt)
    a = np.array(ts)
    print(f"样本 {n} 帧 | 平均 {a.mean():.1f} ms | p50 {np.percentile(a, 50):.1f} ms | "
          f"p95 {np.percentile(a, 95):.1f} ms | 最大 {a.max():.1f} ms")
    print(f"等效帧率上限  : {1000 / a.mean():.1f} fps")


def cmd_matrix(cl, source: str | None, n: int) -> None:
    """扫描 Screenshot 各种格式/尺寸的吞吐，找最优参数。"""
    cases = [
        ("png", 1280, 720, -1), ("png", 640, 360, -1),
        ("jpeg", 1280, 720, 80), ("jpeg", 960, 540, 80),
        ("jpeg", 640, 360, 80), ("jpeg", 480, 270, 75),
    ]
    print(f"{'格式':<6}{'尺寸':<12}{'平均ms':>9}{'p95ms':>9}{'fps':>8}{'KB':>8}")
    best = None
    for fmt, w, h, q in cases:
        try:
            for _ in range(2):
                grab(cl, source, w, h, fmt, q)
            ts, kb = [], 0
            for _ in range(n):
                img, dt = grab(cl, source, w, h, fmt, q)
                ts.append(dt)
                kb = img.nbytes / 1024
            a = np.array(ts)
            fps = 1000 / a.mean()
            print(f"{fmt:<6}{f'{w}x{h}':<12}{a.mean():>9.1f}{np.percentile(a, 95):>9.1f}{fps:>8.1f}{kb:>8.0f}")
            if best is None or fps > best[-1]:
                best = (fmt, w, h, q, fps)
        except Exception as e:  # noqa: BLE001
            print(f"{fmt:<6}{f'{w}x{h}':<12}  FAIL {e}")
    if best:
        print(f"\n最优: {best[0]} {best[1]}x{best[2]} q={best[3]} -> {best[4]:.1f} fps")


def find_vcam(max_idx: int = 6, w: int = 0, h: int = 0) -> tuple[int, cv2.VideoCapture]:
    """找到 OBS Virtual Camera 的索引并打开（可协商分辨率）。"""
    for i in range(max_idx):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            if w and h:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            ok, fr = cap.read()
            if ok and fr is not None and fr.mean() > 1:
                return i, cap
        cap.release()
    raise RuntimeError("未找到可用的摄像头（Virtual Camera 是否已启动？）")


def cmd_vcam(cl, secs: float, w: int = 1280, h: int = 720) -> None:
    """Virtual Camera 通路：OBS 出流 -> OpenCV 采集，测真实帧率与延迟。"""
    try:
        active = bool(cl.get_virtual_cam_status().output_active)
    except Exception:  # noqa: BLE001
        active = False
    if not active:
        cl.start_virtual_cam()
        print("Virtual Camera 已启动，等待 3s ...")
        time.sleep(3)
    else:
        print("Virtual Camera 已在运行")
    idx, cap = find_vcam(w=w, h=h)
    print(f"摄像头索引    : {idx}  协商分辨率 {w}x{h}")
    fr, cnt, lat = None, 0, []
    t0 = time.perf_counter()
    t_end = t0 + secs
    while time.perf_counter() < t_end:
        t1 = time.perf_counter()
        ok, f = cap.read()
        if not ok:
            break
        lat.append((time.perf_counter() - t1) * 1000)
        fr = f
        cnt += 1
    el = time.perf_counter() - t0
    cap.release()
    if fr is None:
        print("未取到帧")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "obs_vcam.png"
    cv2.imwrite(str(p), fr)
    a = np.array(lat)
    print(f"帧尺寸        : {fr.shape}  ({fr.shape[1]}x{fr.shape[0]})")
    print(f"实测帧率      : {cnt / el:.1f} fps  ({cnt} 帧 / {el:.1f}s)")
    print(f"read 阻塞     : 平均 {a.mean():.1f} ms | p95 {np.percentile(a, 95):.1f} ms")
    print(f"已保存        : {p}")
    sz = fr.nbytes / 1024
    print(f"帧大小        : {sz:.0f} KB  再缩到 640x360 只需 {640*360*3/1024:.0f} KB")


def cmd_record(cl, secs: float) -> None:
    cl.start_record()
    print(f"开始录制，{secs:.0f}s 后停止 ...")
    time.sleep(secs)
    r = cl.stop_record()
    print(f"输出文件      : {r.output_path}  (耗时 {r.output_timecode})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["info", "shot", "bench", "matrix", "vcam", "record"])
    ap.add_argument("--source", default=None, help="源/场景名，默认当前场景")
    ap.add_argument("-n", type=int, default=30, help="bench 帧数")
    ap.add_argument("--secs", type=float, default=5.0)
    a = ap.parse_args()
    cl = connect()
    try:
        {"info": lambda: cmd_info(cl),
         "shot": lambda: cmd_shot(cl, a.source),
         "bench": lambda: cmd_bench(cl, a.source, a.n),
         "matrix": lambda: cmd_matrix(cl, a.source, 12),
         "vcam": lambda: cmd_vcam(cl, a.secs),
         "record": lambda: cmd_record(cl, a.secs)}[a.cmd]()
    finally:
        try:
            cl.disconnect()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
