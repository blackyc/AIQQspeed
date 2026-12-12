"""提权驱动桥：在管理员权限下运行的本地服务，负责抓帧与键盘输入。

原因：游戏进程为 elevated（UIPI 会静默丢弃来自低权限进程的合成输入），
且 OpenProcess(VM_READ) 返回 ACCESS_DENIED。桥接进程与本机非提权 Python
通过 127.0.0.1 通信，业务/感知代码不需要反复提权。

协议：请求 = 一行 JSON +\n；响应 = 4 字节大端长度 + JSON 头（可选跟随二进制负载）。
"""
from __future__ import annotations

import argparse
import importlib
import json
import socket
import struct
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qqracing.bridge.context import Context
from qqracing.controller.keyboard import SafetyAbort
from qqracing.game import window
from qqracing.vision.capture import enable_dpi_awareness

HOST = "127.0.0.1"
PORT = 19191


class Bridge:
    def __init__(self, hwnd: int) -> None:
        self.hwnd = hwnd
        self.ctx = Context(hwnd)
        self.kb = self.ctx.kb
        self.g = self.ctx.g
        self.frames = 0
        self.started = time.time()

    def cmd_task(self, req):
        """热加载执行 qqracing/tasks/<name>.py 里的 run(ctx, **params)。

        目的：改动任务逻辑不需要重启提权进程（不用反复点 UAC）。
        """
        name = req["task"]
        params = req.get("params", {})
        mod_name = f"qqracing.tasks.{name}"
        mod = importlib.import_module(mod_name)
        mod = importlib.reload(mod)
        out = mod.run(self.ctx, **params)
        if isinstance(out, tuple):
            return out[0], out[1]
        return out

    # ---------- 命令 ----------
    def cmd_info(self, req):
        b = window.describe(self.hwnd)
        b.update(
            {
                "frames": self.frames,
                "server_uptime": round(time.time() - self.started, 1),
                "is_admin": _is_admin(),
                "pressed": list(self.kb.pressed),
            }
        )
        return {"ok": True, "info": b}

    def cmd_focus(self, req):
        ok = window.focus(self.hwnd)
        return {"ok": ok, "foreground": window.is_foreground(self.hwnd)}

    def cmd_keys(self, req):
        keys = req.get("keys", [])
        self.kb.check_safety(self.hwnd)
        self.kb.set_keys(keys)
        return {"ok": True, "pressed": list(self.kb.pressed)}

    def cmd_tap(self, req):
        key = req["key"].upper()
        self.kb.check_safety(self.hwnd)
        self.kb.tap(key, req.get("hold", 0.05))
        return {"ok": True}

    def cmd_release(self, req):
        self.kb.release_all()
        return {"ok": True, "pressed": []}

    def cmd_stop(self, req):
        self.kb.stop()
        return {"ok": True}

    def cmd_clear_stop(self, req):
        self.kb.clear_stop()
        return {"ok": True}

    def cmd_grab(self, req):
        """抓一帧。payload = PNG 或裸 BGR 字节。"""
        f = self.g.grab()
        self.frames += 1
        img = f.image
        scale = float(req.get("scale", 1.0))
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        meta = {"ok": True, "t": f.t, "w": img.shape[1], "h": img.shape[0], "index": f.index}
        if req.get("format", "raw") == "png":
            ok, buf = cv2.imencode(".png", img)
            meta["format"] = "png"
        else:
            buf = img.tobytes()
            meta["format"] = "bgr"
        if req.get("path"):
            p = Path(req["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), img)
            meta["path"] = str(p)
        if hasattr(buf, "tobytes"):
            buf = buf.tobytes()
        return meta, buf

    def cmd_shot(self, req):
        f = self.g.grab()
        self.frames += 1
        p = Path(req["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), f.image)
        return {"ok": True, "path": str(p), "w": f.image.shape[1], "h": f.image.shape[0]}

    def cmd_click(self, req):
        """房间 UI 用：客户区坐标单击。"""
        from ctypes import wintypes

        import ctypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        box = window.client_box(self.hwnd)
        sx, sy = box.left + int(req["x"]), box.top + int(req["y"])
        sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        ax, ay = int(sx * 65535 / (sw - 1)), int(sy * 65535 / (sh - 1))

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", wintypes.LONG),
                ("dy", wintypes.LONG),
                ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG)),
            ]

        class _U(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("pad", ctypes.c_byte * 32)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        pos = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pos))
        for flags in (0x8001, 0x0002, 0x0004):
            inp = INPUT(type=0)
            inp.u.mi = MOUSEINPUT(ax, ay, 0, flags, 0, None)
            user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
            time.sleep(0.03)
        user32.SetCursorPos(pos.x, pos.y)
        return {"ok": True}

    def cmd_keys_state(self, req):
        return {"ok": True, "keys": self.ctx.key_states()}

    def dispatch(self, req):
        name = req.get("cmd", "")
        fn = getattr(self, f"cmd_{name}", None)
        if fn is None:
            return {"ok": False, "error": f"unknown cmd {name}"}, b""
        try:
            out = fn(req)
        except SafetyAbort as e:
            self.kb.release_all()
            return {"ok": False, "abort": str(e)}, b""
        except Exception as e:
            return {"ok": False, "error": str(e), "trace": traceback.format_exc()}, b""
        if isinstance(out, tuple):
            return out
        return out, b""


def _is_admin() -> bool:
    import ctypes

    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def serve(port: int) -> None:
    hwnd = window.find_window()
    if not hwnd:
        print("未找到游戏窗口", file=sys.stderr)
        sys.exit(2)
    bridge = Bridge(hwnd)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, port))
    srv.listen(4)
    print(f"BRIDGE READY port={port} hwnd={hwnd} admin={_is_admin()}", flush=True)
    import threading

    def handle(conn):
        buf = b""
        try:
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    req = json.loads(line.decode("utf-8"))
                    meta, payload = bridge.dispatch(req)
                    head = json.dumps(meta, ensure_ascii=False).encode("utf-8")
                    conn.sendall(struct.pack(">I", len(head)) + head + payload)
        except Exception:
            traceback.print_exc()
        finally:
            bridge.kb.release_all()
            conn.close()

    while True:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        threading.Thread(target=handle, args=(conn,), daemon=True).start()

    bridge.g.close()


if __name__ == "__main__":
    enable_dpi_awareness()
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    serve(a.port)
