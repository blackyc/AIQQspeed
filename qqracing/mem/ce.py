"""CE 桥客户端：把 Cheat Engine 当"内核级只读内存读取器"用。

为什么要绕这一层：游戏自带 ACE-BASE 驱动，普通进程的
ReadProcessMemory 会被剥权限（err=5），NtReadVirtualMemory 返回
STATUS_ACCESS_DENIED，连 DebugActiveProcess 都被拒。
CE 的 dbk64 是内核读，且**不创建调试对象**，游戏侧看不到。

协议：命名管道 \\\\.\\pipe\\CE_MCP_Bridge_v99，4 字节小端长度 + JSON-RPC。
"""
from __future__ import annotations

import json
import struct
import time
from typing import Any

PIPE_NAME = r"\\.\pipe\CE_MCP_Bridge_v99"
MAX_RESPONSE = 16 * 1024 * 1024


class CEError(RuntimeError):
    pass


class CEClient:
    def __init__(self, timeout: float = 20.0) -> None:
        self.timeout = timeout
        self._win32file = None
        self._handle = None

    # ---------- 管道 ----------
    def connect(self) -> None:
        import win32file

        self._win32file = win32file
        deadline = time.time() + self.timeout
        while True:
            try:
                self._handle = win32file.CreateFile(
                    PIPE_NAME,
                    win32file.GENERIC_READ | win32file.GENERIC_WRITE,
                    0,
                    None,
                    win32file.OPEN_EXISTING,
                    0,
                    None,
                )
                return
            except Exception as e:
                code = getattr(e, "winerror", None)
                if code is None and e.args:
                    code = e.args[0]
                # 231=ERROR_PIPE_BUSY：插件连接间有约 50ms 重建窗口
                if code in (2, 231) and time.time() < deadline:
                    time.sleep(0.1)
                    continue
                raise

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._win32file.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *a):
        self.close()

    # ---------- RPC ----------
    def call(self, method: str, params: dict | None = None) -> Any:
        if self._handle is None:
            self.connect()
        req = {"jsonrpc": "2.0", "method": method, "params": params or {}, "id": int(time.time() * 1000)}
        payload = json.dumps(req, ensure_ascii=False).encode("utf-8")
        wf = self._win32file
        wf.WriteFile(self._handle, struct.pack("<I", len(payload)))
        wf.WriteFile(self._handle, payload)
        header = self._read_exact(4)
        (length,) = struct.unpack("<I", header)
        if length > MAX_RESPONSE:
            raise CEError(f"响应过大: {length}")
        body = self._read_exact(length)
        resp = json.loads(body.decode("utf-8", errors="replace"))
        if "error" in resp and resp["error"]:
            err = resp["error"]
            raise CEError(err.get("message") if isinstance(err, dict) else str(err))
        return resp.get("result", resp)

    def _read_exact(self, size: int) -> bytes:
        wf = self._win32file
        out = b""
        while len(out) < size:
            chunk = wf.ReadFile(self._handle, size - len(out))[1]
            if not chunk:
                raise CEError("CE 管道被关闭")
            out += chunk
        return out

    # ---------- 语义封装 ----------
    def ping(self) -> dict:
        return self.call("ping")

    def lua(self, code: str) -> Any:
        r = self.call("evaluate_lua", {"code": code})
        if isinstance(r, dict):
            if r.get("success") is False:
                raise CEError(r.get("error") or "lua 执行失败")
            return r.get("result")
        return r

    def open_process(self, pid: int) -> dict:
        return self.call("open_process", {"process_id_or_name": pid})

    def opened_pid(self) -> int:
        r = self.call("get_opened_process_id")
        return int(r.get("process_id", 0) or 0)

    HELPERS = """
    function qq_read_many(cr3, addrs, sizes)
      local out = {}
      for i = 1, #addrs do
        local a, n = addrs[i], sizes[i]
        local buf = {}
        local done = 0
        while done < n do
          local va = a + done
          local room = 4096 - (va % 4096)
          local take = math.min(room, n - done)
          local pa = getPhysicalAddressCR3(cr3, va)
          if not pa then return nil, "unpaged:" .. string.format("%x", va) end
          local t = dbk_readPhysicalMemory(pa, take)
          if not t then return nil, "readfail:" .. string.format("%x", va) end
          for k = 1, #t do buf[#buf + 1] = string.format("%02x", t[k]) end
          done = done + take
        end
        out[#out + 1] = table.concat(buf)
      end
      return table.concat(out, "|")
    end
    """

    def install_helpers(self) -> None:
        self.lua(self.HELPERS + "\nreturn 1")

    def cr3(self) -> int:
        v = self.lua("local x = dbk_getCR3() if x == nil then return nil end return string.format('%x', x)")
        if not v:
            raise CEError("拿不到 CR3（dbk 未就绪）")
        return int(v, 16)

    def read_many(self, cr3: int, spans: list[tuple[int, int]]) -> list[bytes]:
        """一次 RPC 读多个地址段。spans=[(addr,size), ...]"""
        addrs = "{" + ",".join(str(a) for a, _ in spans) + "}"
        sizes = "{" + ",".join(str(n) for _, n in spans) + "}"
        r = self.lua(f"local s, e = qq_read_many({cr3}, {addrs}, {sizes}) if not s then return 'ERR:'..tostring(e) end return s")
        if not r or str(r).startswith("ERR:"):
            raise CEError(f"批量读取失败 {r}")
        parts = str(r).split("|")
        if len(parts) != len(spans):
            raise CEError(f"返回段数不匹配 {len(parts)} != {len(spans)}")
        return [bytes.fromhex(p) for p in parts]

    def read(self, cr3: int, addr: int, size: int) -> bytes:
        return self.read_many(cr3, [(addr, size)])[0]

    # ---------- 内核读取模式 ----------
    def enable_kernel_read(self) -> dict:
        """载入 dbk 并把 ReadProcessMemory 指针切到内核实现（不创建调试对象）。"""
        code = """
        local ok1, r1 = pcall(dbk_initialize)
        local ok2, r2 = pcall(dbk_useKernelmodeProcessMemoryAccess)
        local ok3, r3 = pcall(dbk_useKernelmodeQueryMemoryRegions)
        return string.format("init=%s/%s mem=%s/%s reg=%s/%s",
            tostring(ok1), tostring(r1), tostring(ok2), tostring(r2), tostring(ok3), tostring(r3))
        """
        return {"raw": self.lua(code)}
