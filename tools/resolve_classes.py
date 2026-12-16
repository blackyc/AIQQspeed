"""按 RTTI 解析 Top-Kart.dll 的类实例地址（MSVC x64 RTTI → COL → vtable → 实例）。"""
from __future__ import annotations
import json, struct, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from rs_mcp import RsMcp, read_bytes, set_target

MOD_BASE = 0x7FFFBA060000
MOD_SIZE = 44224512
MOD_END = MOD_BASE + MOD_SIZE
PID = 14716

def u64(b: bytes, o: int = 0) -> int:
    return struct.unpack_from("<Q", b, o)[0]

def u32(b: bytes, o: int = 0) -> int:
    return struct.unpack_from("<I", b, o)[0]

class Resolver:
    def __init__(self, m: RsMcp) -> None:
        self.m = m
        set_target(m, PID)
        self.rtti = {x["name"]: int(x["addr"], 16) for x in json.loads(
            (ROOT / "data" / "reports" / "topkart_rtti.json").read_text(encoding="utf-8"))}

    def find_cols(self, name: str):
        addr = self.rtti.get(name)
        if not addr:
            return []
        td = addr - 0x10
        rva = td - MOD_BASE
        pat = " ".join("\\x%02x" % b for b in struct.pack("<I", rva))
        hits = self.m.call("rs_aob_scan", {"pattern": pat, "start": hex(MOD_BASE), "end": hex(MOD_END), "limit": 200})
        cols = []
        for hs in hits.get("addresses", []) or []:
            h = int(hs, 16)
            col = h - 0xC
            try:
                buf = read_bytes(self.m, col, 0x18)
            except Exception:
                continue
            if len(buf) < 0x18 or u32(buf, 0) != 1:
                continue
            cols.append((col, u32(buf, 4)))
        return cols

    def resolve(self, name: str):
        out = []
        for col, off in self.find_cols(name):
            ptrs = self.m.call("rs_pointer_scan", {"target": hex(col), "start": hex(MOD_BASE), "end": hex(MOD_END), "limit": 20})
            for slot in ptrs.get("addresses", []) or []:
                vt = int(slot, 16) + 8
                insts = self.m.call("rs_pointer_scan", {"target": hex(vt), "start": "0x10000", "end": "0x7FFFFFFFFFFF", "limit": 30})
                for ins in insts.get("addresses", []) or []:
                    out.append({"class": name, "col": hex(col), "offset": hex(off), "vtable": hex(vt), "instance": hex(int(ins, 16))})
        return out

if __name__ == "__main__":
    names = sys.argv[1:] or ["CMultiSegmentMapMgr", "CRecordMgr", "CPlayerRankComponent", "CTopRaceRankMatchMgr", "CKartTestModeMgr", "CAnimKartTrack", "CCoreKartAction", "CNxPlayerActionHelper", "CNxPlayerMgr", "CPointKartTrack"]
    m = RsMcp(); r = Resolver(m)
    ans = {}
    for n in names:
        key = ".?AV" + n + "@@"
        ans[n] = r.resolve(key)
        print(n, json.dumps(ans[n], ensure_ascii=False))
    out = ROOT / "data" / "reports" / "class_instances.json"
    old = {}
    if out.exists():
        try: old = json.loads(out.read_text(encoding="utf-8"))
        except Exception: old = {}
    old.update(ans)
    out.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out)