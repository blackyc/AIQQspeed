"""ReverseSword MCP HTTP 轻量客户端（streamable-http, JSON-RPC 2.0）。"""
from __future__ import annotations
import json, urllib.request

URL = "http://127.0.0.1:13337/ReverseSwordMcp"

class RsMcp:
    def __init__(self, url: str = URL, timeout: float = 60.0) -> None:
        self.url = url
        self.timeout = timeout
        body = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "clientInfo": {"name": "dsh", "version": "1"}}}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            self.sid = r.headers.get("Mcp-Session-Id", "")
            r.read()
        self.hdr = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.sid:
            self.hdr["Mcp-Session-Id"] = self.sid
        note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        try:
            urllib.request.urlopen(urllib.request.Request(self.url, data=json.dumps(note).encode(), headers=self.hdr, method="POST"), timeout=self.timeout).read()
        except Exception:
            pass
        self._id = 2

    @staticmethod
    def _parse(raw: str, ct: str) -> dict:
        if "text/event-stream" in (ct or ""):
            lines = [l[5:].strip() for l in raw.splitlines() if l.startswith("data:")]
            return json.loads(lines[-1]) if lines else {}
        return json.loads(raw)

    def raw(self, name: str, args: dict | None = None) -> dict:
        body = {"jsonrpc": "2.0", "id": self._id, "method": "tools/call",
                "params": {"name": name, "arguments": args or {}}}
        self._id += 1
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=self.hdr, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            obj = self._parse(r.read().decode("utf-8", "replace"), r.headers.get("Content-Type", ""))
        if "error" in obj:
            raise RuntimeError(f"MCP error: {obj['error']}")
        return obj.get("result", {})

    def call(self, name: str, args: dict | None = None):
        res = self.raw(name, args)
        content = res.get("content", [])
        txt = "".join(c.get("text", "") for c in content if c.get("type") == "text")
        if res.get("isError"):
            raise RuntimeError(f"{name} failed: {txt}")
        try:
            return json.loads(txt) if txt else res
        except Exception:
            return txt

def set_target(m: RsMcp, pid: int) -> dict:
    return m.call("rs_set_target", {"pid": pid})

def read_bytes(m: RsMcp, addr: int, size: int) -> bytes:
    out = bytearray()
    while len(out) < size:
        n = min(4096, size - len(out))
        d = m.call("rs_read_memory", {"address": hex(addr + len(out)), "size": n, "type": "bytes"})
        out += bytes.fromhex(str(d.get("hex", "")).replace(" ", ""))
    return bytes(out)

if __name__ == "__main__":
    m = RsMcp()
    print(json.dumps(m.call("rs_status"), ensure_ascii=False)[:600])