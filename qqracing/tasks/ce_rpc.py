r"""任务：从提权桥进程内调用 Cheat Engine 的 MCP 命名管道。

这样非提权的 DSH shell 不必直接打开 CE 管道；桥进程管理员权限可访问
\\.\pipe\CE_MCP_Bridge_v99。所有操作只读或仅切换读取模式。
"""
from __future__ import annotations

import importlib
import struct
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import qqracing.mem.ce as ce_mod


def _int(v):
    return int(str(v), 0) if isinstance(v, str) else int(v)


def run(ctx, **params):
    # 桥进程常驻；热加载任务时连同 CE 客户端一起重载，便于不重启桥就更新重试逻辑。
    importlib.reload(ce_mod)
    CEClient = ce_mod.CEClient
    op = params.get("op", "ping")
    timeout = float(params.get("timeout", 20.0))
    out = {"op": op}
    try:
        with CEClient(timeout=timeout) as ce:
            if op == "ping":
                out["result"] = ce.ping()
            elif op == "opened_pid":
                out["result"] = ce.opened_pid()
            elif op == "open_process":
                out["result"] = ce.open_process(_int(params["pid"]))
            elif op == "cr3":
                out["result"] = hex(ce.cr3())
            elif op == "enable_kernel_read":
                out["result"] = ce.enable_kernel_read()
            elif op == "lua":
                out["result"] = ce.lua(params["code"])
            elif op == "rpc":
                out["result"] = ce.call(params["rpc_method"], params.get("rpc_params") or {})
            elif op == "prepare":
                r = {}
                try:
                    r["enable"] = ce.enable_kernel_read()
                except Exception as e:
                    r["enable_err"] = repr(e)
                try:
                    ce.install_helpers()
                    r["helpers"] = True
                except Exception as e:
                    r["helpers"] = False
                    r["helpers_err"] = repr(e)
                try:
                    r["cr3"] = hex(ce.cr3())
                except Exception as e:
                    r["cr3_err"] = repr(e)
                out["result"] = r
            elif op == "read":
                cr3 = _int(params["cr3"]) if params.get("cr3") is not None else ce.cr3()
                addr = _int(params["addr"])
                size = int(params["size"])
                b = ce.read(cr3, addr, size)
                out.update(cr3=hex(cr3), addr=hex(addr), size=size, hex=b.hex())
            elif op == "read_f32":
                cr3 = _int(params["cr3"]) if params.get("cr3") is not None else ce.cr3()
                addr = _int(params["addr"])
                count = int(params.get("count", 1))
                b = ce.read(cr3, addr, count * 4)
                out.update(cr3=hex(cr3), addr=hex(addr), count=count,
                           values=list(struct.unpack("<%df" % count, b)))
            elif op == "read_many":
                cr3 = _int(params["cr3"]) if params.get("cr3") is not None else ce.cr3()
                spans = [(_int(a), int(n)) for a, n in params["spans"]]
                parts = ce.read_many(cr3, spans)
                out.update(cr3=hex(cr3), items=[
                    {"addr": hex(a), "size": n, "hex": b.hex()}
                    for (a, n), b in zip(spans, parts)
                ])
            elif op == "info":
                r = {}
                for key, fn in (("ping", ce.ping), ("opened_pid", ce.opened_pid)):
                    try:
                        r[key] = fn()
                    except Exception as e:
                        r[key + "_err"] = repr(e)
                try:
                    r["cr3"] = hex(ce.cr3())
                except Exception as e:
                    r["cr3_err"] = repr(e)
                out["result"] = r
            else:
                return {"ok": False, "error": "unknown op: %s" % op}
        return {"ok": True, **out}
    except Exception as e:
        return {"ok": False, "op": op, "error": "%s: %s" % (type(e).__name__, e),
                "trace": traceback.format_exc()}
