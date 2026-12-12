"""等待「管理员权限的 OBS」就绪，然后绑定游戏采集并验证。

游戏 GameApp.exe 以管理员运行，非提升的 OBS 无法 hook / WGC 捕获，
必须先手动以管理员身份启动 OBS，本脚本负责后续自动化。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "frames"

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
a32 = ctypes.WinDLL("advapi32", use_last_error=True)


def pids(name: str) -> list[int]:
    r = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}", "/FO", "CSV", "/NH"],
                       capture_output=True, text=True)
    out = []
    for line in r.stdout.strip().splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) > 1 and parts[1].isdigit():
            out.append(int(parts[1]))
    return out


def elevation(pid: int) -> int:
    """1=未提升 2=已提升 0=无法打开"""
    h = k32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
    if not h:
        return 0
    tok = wt.HANDLE()
    if not a32.OpenProcessToken(h, 0x0008, ctypes.byref(tok)):
        k32.CloseHandle(h)
        return 0
    v, rl = ctypes.c_uint(0), ctypes.c_uint(0)
    ok = a32.GetTokenInformation(tok, 18, ctypes.byref(v), 4, ctypes.byref(rl))
    k32.CloseHandle(tok)
    k32.CloseHandle(h)
    return v.value if ok else 0


def wait_obs(timeout: float = 300) -> tuple[int, bool]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        ps = pids("obs64.exe")
        if ps:
            e = max(elevation(p) for p in ps)
            if e == 2:
                return ps[0], True
            print(f"[{time.time()-t0:5.0f}s] OBS 在运行但未提升 (elev={e}) ...", flush=True)
        else:
            print(f"[{time.time()-t0:5.0f}s] 等待 OBS 启动 ...", flush=True)
        time.sleep(4)
    return 0, False


def wait_ws(timeout: float = 90):
    from qqracing.vision.obs import ObsLink
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            cl = ObsLink()
            cl.version()
            return cl
        except Exception as e:  # noqa: BLE001
            print(f"[ws] {e} ...", flush=True)
            time.sleep(4)
    return None


def bind(cl, source: str) -> str | None:
    r = cl.client.get_input_properties_list_property_items(source, "window")
    items = r.property_items if hasattr(r, "property_items") else r
    names = [it.get("itemName") for it in items if isinstance(it, dict)]
    hit = [n for n in names if n and "gameapp" in n.lower()]
    if not hit:
        return None
    cl.client.set_input_settings(source, {"capture_mode": "window", "window": hit[0]}, True)
    time.sleep(1.5)
    return hit[0]


def probe(cl, source: str, size=(1280, 800)) -> dict:
    from qqracing.vision.obs import ObsGrabber
    g = ObsGrabber(backend="screenshot", size=size, fmt="jpeg", quality=90, source=source, link=cl)
    try:
        f = None
        for _ in range(4):
            f = g.grab()
            time.sleep(0.25)
    finally:
        g.close()
    img = f.image
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"cap_{source}.jpg"
    cv2.imwrite(str(p), img)
    return {"source": source, "shape": list(img.shape), "mean": round(float(img.mean()), 1),
            "dark": round(float((img.max(axis=2) < 10).mean()), 3), "saved": str(p),
            "ok": float(img.mean()) > 3 and float((img.max(axis=2) < 10).mean()) < 0.97}


def main() -> None:
    pid, ok = wait_obs()
    if not ok:
        print("超时：未检测到管理员权限的 OBS")
        sys.exit(1)
    print(f"OBS 已是管理员权限 pid={pid}，等待 WebSocket ...")
    cl = wait_ws()
    if cl is None:
        print("WebSocket 未就绪")
        sys.exit(1)
    with cl:
        print("场景:", cl.current_scene(), "源:", cl.sources())
        results = []
        for src in ("游戏采集", "窗口采集", "显示器采集"):
            try:
                tgt = bind(cl, src)
                if not tgt:
                    print(f"{src}: 未找到 GameApp 窗口"); continue
                r = probe(cl, src)
                results.append(r)
                print(f"{src}: {r['shape']} mean={r['mean']} dark={r['dark']} -> {'OK' if r['ok'] else '黑屏'}")
            except Exception as e:  # noqa: BLE001
                print(f"{src}: ERR {e}")
        good = [r for r in results if r["ok"]]
        print("\n可用源:", [r["source"] for r in good] or "无")
        print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
