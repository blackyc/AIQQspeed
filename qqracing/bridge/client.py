"""桥接客户端：非提权 Python 通过 127.0.0.1 调用提权驱动。

用法：
    c = Bridge()
    c.info(); c.focus(); c.keys(["UP"]); f = c.grab()
    c.tap("ENTER"); c.release(); c.stop()
"""
from __future__ import annotations

import json
import socket
import struct

import numpy as np

HOST = "127.0.0.1"
PORT = 19191


class BridgeError(RuntimeError):
    pass


class Bridge:
    def __init__(self, host: str = HOST, port: int = PORT, timeout: float = 10.0) -> None:
        self.addr = (host, port)
        self.timeout = timeout
        self._sock: socket.socket | None = None

    # ---------- 连接 ----------
    def connect(self) -> None:
        s = socket.create_connection(self.addr, timeout=self.timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = s

    def close(self) -> None:
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *a):
        self.close()

    # ---------- 协议 ----------
    def _recv_exact(self, n: int) -> bytes:
        assert self._sock
        buf = b""
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise BridgeError("连接被关闭")
            buf += chunk
        return buf

    def call(self, **req) -> tuple[dict, bytes]:
        if self._sock is None:
            self.connect()
        line = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
        self._sock.sendall(line)
        (hlen,) = struct.unpack(">I", self._recv_exact(4))
        meta = json.loads(self._recv_exact(hlen).decode("utf-8"))
        payload = b""
        if meta.get("format") == "bgr":
            size = int(meta["w"]) * int(meta["h"]) * 3
            payload = self._recv_exact(size)
        elif meta.get("format") == "png":
            # PNG 长度事先未知 -> server 未发送长度；改用 path 方式
            raise BridgeError("png 负载请使用 path 参数")
        if not meta.get("ok"):
            raise BridgeError(meta.get("abort") or meta.get("error") or "未知错误")
        return meta, payload

    # ---------- 便捷 ----------
    def ping(self) -> dict:
        return self.call(cmd="info")[0]

    def info(self) -> dict:
        return self.call(cmd="info")[0]["info"]

    def focus(self) -> bool:
        return bool(self.call(cmd="focus")[0]["ok"])

    def keys(self, keys: list[str]) -> list[str]:
        return self.call(cmd="keys", keys=keys)[0]["pressed"]

    def tap(self, key: str, hold: float = 0.05) -> None:
        self.call(cmd="tap", key=key, hold=hold)

    def key_states(self) -> dict[str, int]:
        """当前真实按键状态，由提权进程读取（绕开 UIPI）。"""
        return self.call(cmd="keys_state")[0]["keys"]

    def release(self) -> None:
        self.call(cmd="release")

    def stop(self) -> None:
        self.call(cmd="stop")

    def clear_stop(self) -> None:
        self.call(cmd="clear_stop")

    def click(self, x: int, y: int) -> None:
        self.call(cmd="click", x=x, y=y)

    def shot(self, path: str) -> str:
        return self.call(cmd="shot", path=path)[0]["path"]

    def grab(self, scale: float = 1.0) -> tuple[np.ndarray, float]:
        meta, payload = self.call(cmd="grab", scale=scale, format="bgr")
        img = np.frombuffer(payload, dtype=np.uint8).reshape(meta["h"], meta["w"], 3)
        return img, float(meta["t"])
