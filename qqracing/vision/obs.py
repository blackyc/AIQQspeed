"""OBS 采集后端：python -> OBS(WebSocket) -> 帧。

两种取帧通路：
  - ``ObsGrabber(backend="vcam")``       OBS 虚拟摄像头 -> OpenCV，连续 60fps，无逐帧请求开销（推荐）
  - ``ObsGrabber(backend="screenshot")`` WebSocket GetSourceScreenshot，按需取帧，640x360 JPEG ≈100fps

与 ``vision.capture.Frame`` 保持同一接口，可直接替换 mss 抓帧器。
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .capture import Frame

OBS_CFG = Path(os.environ.get("APPDATA", "")) / "obs-studio/plugin_config/obs-websocket/config.json"
DEFAULT_PASSWORD = ""


def read_ws_config() -> dict:
    cfg = json.loads(OBS_CFG.read_text(encoding="utf-8"))
    if not cfg.get("server_enabled"):
        raise RuntimeError(
            "OBS WebSocket 未启用：OBS -> 工具 -> WebSocket 服务器设置 -> 启用 WebSocket 服务器"
        )
    return cfg


class ObsLink:
    """OBS WebSocket 控制端：场景/录制/虚拟摄像头。"""

    def __init__(self, host: str = "127.0.0.1", port: int | None = None,
                 password: str | None = None, timeout: float = 5) -> None:
        import obsws_python as obs

        cfg = read_ws_config()
        self.client = obs.ReqClient(
            host=host,
            port=port or cfg["server_port"],
            password=password if password is not None else cfg["server_password"],
            timeout=timeout,
        )

    # --- 信息 ---
    def version(self) -> tuple[str, str]:
        v = self.client.get_version()
        return v.obs_version, v.obs_web_socket_version

    def current_scene(self) -> str:
        return self.client.get_current_program_scene().current_program_scene_name

    def scenes(self) -> list[str]:
        return [s["sceneName"] for s in self.client.get_scene_list().scenes]

    def sources(self, scene: str | None = None) -> list[str]:
        return [s["sourceName"] for s in self.client.get_scene_item_list(scene or self.current_scene()).scene_items]

    def video(self) -> tuple[int, int, float]:
        v = self.client.get_video_settings()
        return v.base_width, v.base_height, v.fps_numerator / max(1, v.fps_denominator)

    def recording(self) -> tuple[bool, str]:
        st = self.client.get_record_status()
        return bool(st.output_active), st.output_timecode

    # --- 控制 ---
    def switch_scene(self, name: str) -> None:
        self.client.set_current_program_scene(name)

    def start_record(self) -> None:
        self.client.start_record()

    def stop_record(self) -> tuple[str, str]:
        r = self.client.stop_record()
        return getattr(r, "output_path", ""), getattr(r, "output_timecode", "-")

    def vcam(self, on: bool = True) -> None:
        active = bool(self.client.get_virtual_cam_status().output_active)
        if on and not active:
            self.client.start_virtual_cam()
        elif not on and active:
            self.client.stop_virtual_cam()

    def vcam_active(self) -> bool:
        return bool(self.client.get_virtual_cam_status().output_active)

    def close(self) -> None:
        try:
            self.client.disconnect()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "ObsLink":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ObsGrabber:
    """OBS 帧源，接口同 ``vision.capture.Grabber``。

    backend="vcam"        虚拟摄像头连续流（默认，60fps）
    backend="screenshot"  WebSocket 按需截图（无虚拟摄像头时可用）
    """

    def __init__(self, backend: str = "vcam", size: tuple[int, int] | None = (1280, 720),
                 source: str | None = None, fmt: str = "jpeg", quality: int = 85,
                 cam_index: int | None = None, link: ObsLink | None = None) -> None:
        self.backend = backend
        self.size = size
        self.source = source
        self.fmt = fmt
        self.quality = quality
        self._index = 0
        self._cap: cv2.VideoCapture | None = None
        self._own_link = link is None
        self.link = link or ObsLink()

        if backend == "vcam":
            self.link.vcam(True)
            time.sleep(1.5)
            self._cap = self._open_cam(cam_index)
        elif backend == "screenshot":
            pass
        else:
            raise ValueError(f"未知 backend: {backend}")

    @staticmethod
    def _probe(cap: "cv2.VideoCapture", timeout: float = 1.5):
        """带超时的 read：被占用的虚拟摄像头会无限阻塞，必须能打断。"""
        import threading

        box: dict = {}

        def rd() -> None:
            try:
                box["v"] = cap.read()
            except Exception as e:  # noqa: BLE001
                box["e"] = e

        th = threading.Thread(target=rd, daemon=True)
        th.start()
        th.join(timeout)
        return box.get("v", (False, None)), th.is_alive()

    def _open_cam(self, idx: int | None) -> cv2.VideoCapture:
        """打开虚拟摄像头。OBS 刚启动/刚开 vcam 时设备要几秒才可用，必须重试。"""
        deadline = time.monotonic() + 25.0
        last_err = ""
        cycled = False
        while time.monotonic() < deadline:
            candidates = [idx] if idx is not None else list(range(6))
            for i in candidates:
                cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release()
                    continue
                if self.size:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
                (ok, fr), hung = self._probe(cap)
                if hung:
                    last_err = "read 阻塞（设备被占用）"
                    cap.release()
                    break
                if ok and fr is not None and fr.mean() > 1:
                    if self.size and (fr.shape[1], fr.shape[0]) != tuple(self.size):
                        pass  # 尺寸由上层 resize 处理，这里不拦
                    return cap
                last_err = "读到空帧" if ok else "read 失败"
                cap.release()
            try:
                if not cycled:      # 被占用时"关-开"一次复位设备
                    self.link.vcam(False)
                    time.sleep(1.5)
                    self.link.vcam(True)
                    time.sleep(3.0)
                    cycled = True
                else:
                    self.link.vcam(True)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.5)
        raise RuntimeError(
            f"打开 OBS 虚拟摄像头失败（{last_err}）：确认 OBS 右下『启动虚拟摄像机』已开，"
            "且 OBS 以管理员身份运行"
        )

    def grab(self) -> Frame:
        if self.backend == "vcam":
            ok, img = self._cap.read()
            if not ok:
                raise RuntimeError("虚拟摄像头读帧失败")
        else:
            src = self.source or self.link.current_scene()
            w, h = self.size or (1280, 720)
            r = self.link.client.get_source_screenshot(src, self.fmt, w, h, self.quality)
            raw = base64.b64decode(r.image_data.split(",", 1)[1])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError("截图解码失败")
        self._index += 1
        return Frame(image=img, t=time.monotonic(), index=self._index)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._own_link:
            self.link.close()

    def __enter__(self) -> "ObsGrabber":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def quick_check(seconds: float = 3.0) -> dict:
    """自检：连 OBS -> 启虚拟摄像头 -> 抓 N 帧 -> 返回统计。"""
    with ObsLink() as link:
        ver, ws = link.version()
        w, h, fps = link.video()
        link.vcam(True)
        time.sleep(1.5)
        g = ObsGrabber(backend="vcam", link=link)
        try:
            t0 = time.perf_counter()
            n = 0
            last = None
            while time.perf_counter() - t0 < seconds:
                last = g.grab()
                n += 1
            el = time.perf_counter() - t0
            return {
                "obs": ver, "ws": ws, "canvas": f"{w}x{h}@{fps:g}",
                "scene": link.current_scene(), "frames": n, "fps": n / el,
                "shape": last.image.shape if last else None,
            }
        finally:
            g.close()


if __name__ == "__main__":
    print(json.dumps(quick_check(float(sys.argv[1]) if len(sys.argv) > 1 else 3.0),
                     ensure_ascii=False, indent=2))
