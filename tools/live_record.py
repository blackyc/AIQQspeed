"""实时同步采集：截图帧 + 按键真值 + 内存轨迹（纯内存方案，不再依赖视觉模型）。

每帧一行 JSONL，帧与内存通过同一行 n 绑定，截图存 data/captures/frames_<stamp>/<n>.jpg。
内存地址按当前 GameApp 进程（PID 10580）重定位后作为默认值，可用 --pid/--kart 等覆盖。

依赖：ReverseSword MCP（tools/rs_mcp.py，127.0.0.1:13337）和已启动的提权 Bridge（127.0.0.1:19191）。
用法：
    python tools/live_record.py --seconds 30 --hz 10 --no-drive
    python tools/live_record.py --seconds 30 --hz 10            # 按时间线驱动并同步记录
"""
from __future__ import annotations
import argparse, json, struct, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from rs_mcp import RsMcp, read_bytes, set_target

# 当前进程默认地址（PID 10580，Top-Kart.dll base 0x7FFD1B4B0000；重定位方法见 docs/内存解析-*.md）
PID = 10580
CHASSIS = 0x107558A00  # CChassisSimulator; +0x88 = x,y,z
KART = 0x106F6D600     # CCoreKart; +0x124 vel?, +0x4b0 wheels[4]
COLL = 0xFFEA9980      # CCoreKartCollision
DRIFT = 0x11B91AA00    # CDriftCenter
MOTOR = 0x11A8E6B40    # CCarMotorControl
TRACK = 0xE16C9520     # CPointKartTrack


def f32s(buf: bytes, off: int, n: int):
    return [round(v, 5) for v in struct.unpack_from("<%df" % n, buf, off)]


class Reader:
    def __init__(self, m: RsMcp, pid: int, addrs: dict[str, int]) -> None:
        self.m = m
        self.addrs = addrs
        set_target(m, pid)

    def sample(self) -> dict:
        a = self.addrs
        ch = read_bytes(self.m, a["chassis"], 0x120)
        ka = read_bytes(self.m, a["kart"], 0x620)
        co = read_bytes(self.m, a["coll"], 0x100)
        dr = read_bytes(self.m, a["drift"], 0x100)
        mo = read_bytes(self.m, a["motor"], 0x1600)
        tr = read_bytes(self.m, a["track"], 0x3400)
        x, y, z = f32s(ch, 0x88, 3)
        wheels = [f32s(ka, 0x4b0 + i * 12, 3) for i in range(4)]
        return {
            "chassis": {"x": x, "y": y, "z": z,
                        "v124": f32s(ka, 0x124, 6), "v148": f32s(ka, 0x148, 5),
                        "mat40": f32s(ch, 0x40, 16)},
            "wheels": wheels,
            "collision": {"c8": f32s(co, 0xc8, 6), "d4": f32s(co, 0xd4, 4)},
            "drift": {"a8": f32s(dr, 0xa8, 5)},
            "motor": {"a0": f32s(mo, 0xa0, 4), "14f0": f32s(mo, 0x14f0, 6)},
            "track": {"330": f32s(tr, 0x330, 6), "3340": f32s(tr, 0x3340, 4)},
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=28.0)
    ap.add_argument("--hz", type=float, default=8.0)
    ap.add_argument("--no-drive", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--pid", type=int, default=PID)
    ap.add_argument("--kart", type=lambda s: int(s, 0), default=KART)
    ap.add_argument("--chassis", type=lambda s: int(s, 0), default=CHASSIS)
    ap.add_argument("--coll", type=lambda s: int(s, 0), default=COLL)
    ap.add_argument("--drift", type=lambda s: int(s, 0), default=DRIFT)
    ap.add_argument("--motor", type=lambda s: int(s, 0), default=MOTOR)
    ap.add_argument("--track", type=lambda s: int(s, 0), default=TRACK)
    ap.add_argument("--jpg-quality", type=int, default=92)
    a = ap.parse_args()

    out_dir = ROOT / "data" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    suffix = ("_" + a.tag) if a.tag else ""
    jsonl = out_dir / f"live_sync{suffix}_{stamp}.jsonl"
    frames_dir = ROOT / "data" / "captures" / f"frames{suffix}_{stamp}"
    frames_dir.mkdir(parents=True, exist_ok=True)

    m = RsMcp()
    rd = Reader(m, a.pid, {"chassis": a.chassis, "kart": a.kart, "coll": a.coll,
                           "drift": a.drift, "motor": a.motor, "track": a.track})

    from qqracing.bridge.client import Bridge
    bridge = Bridge()
    bridge.connect()
    info = bridge.info()
    bridge.focus()
    time.sleep(0.2)
    bridge.release()
    print("bridge ok admin=", info.get("is_admin"), "hwnd=", info.get("hwnd"), flush=True)

    # 时间线（秒）: (开始, 结束, 动作)
    plan = [
        (0.0, 1.0, ["release"]),
        (1.0, 4.0, ["keys", ["UP"]]),
        (4.0, 6.0, ["keys", ["UP", "LEFT"]]),
        (6.0, 8.0, ["keys", ["UP"]]),
        (8.0, 10.0, ["release"]),
        (10.0, 12.5, ["keys", ["UP"]]),
        (12.5, 14.0, ["release"]),
        (14.0, 16.0, ["keys", ["UP", "RIGHT"]]),
        (16.0, 18.0, ["release"]),
    ]

    def apply(action):
        if a.no_drive:
            return
        try:
            if action[0] == "keys":
                bridge.focus()
                bridge.keys(action[1])
            else:
                bridge.release()
        except Exception as e:
            print("drive err", e, flush=True)

    t0 = time.monotonic()
    next_t = t0
    plan_i = 0
    n = 0
    t_last = None
    last_pos = None
    prev_keys = None
    prev_focus_check = 0.0
    try:
        with open(jsonl, "w", encoding="utf-8") as fh:
            while True:
                el = time.monotonic() - t0
                if el >= a.seconds:
                    break
                while plan_i < len(plan) and el >= plan[plan_i][1]:
                    plan_i += 1
                if plan_i < len(plan) and not a.no_drive:
                    s, e, act = plan[plan_i]
                    if plan_i != prev_keys:
                        apply(act)
                        prev_keys = plan_i

                if time.monotonic() - prev_focus_check > 1.0:
                    try:
                        finfo = bridge.info()
                        if not finfo.get("foreground"):
                            bridge.focus()
                            time.sleep(0.05)
                    except Exception:
                        pass
                    prev_focus_check = time.monotonic()

                try:
                    img, t_grab = bridge.grab()
                except Exception as e:
                    print("grab err", e, flush=True)
                    time.sleep(0.05)
                    continue
                fpath = frames_dir / f"{n:05d}.jpg"
                cv2.imwrite(str(fpath), img, [cv2.IMWRITE_JPEG_QUALITY, a.jpg_quality])

                keys = bridge.key_states()
                vis = {}

                tb = time.monotonic()
                try:
                    smp = rd.sample()
                    mem_err = None
                except Exception as e:
                    smp = {}
                    mem_err = str(e)
                ta = time.monotonic()

                now = ta
                dt = (now - t_last) if t_last else 0.0
                pos = None
                vd = None
                if "chassis" in smp:
                    pos = (smp["chassis"]["x"], smp["chassis"]["y"], smp["chassis"]["z"])
                    if last_pos is not None and (t_grab - (t_last or t_grab)) > 0:
                        dtt = max(1e-3, t_grab - t_last)
                        vd = [round((pos[i] - last_pos[i]) / dtt, 5) for i in range(3)]
                        last_pos = pos
                    elif last_pos is None:
                        last_pos = pos

                rec = {
                    "n": n,
                    "t": round(t_grab - t0, 4),
                    "t_mem_before": round(tb - t0, 4),
                    "t_mem_after": round(ta - t0, 4),
                    "dt": round(dt, 4),
                    "frame": str(fpath.relative_to(ROOT)).replace("\\", "/"),
                    "key_states": keys,
                    "action": {k: int(keys.get(k, 0)) for k in
                               ("accel", "nitro", "brake", "left", "right", "drift", "item")},
                    "pos": pos,
                    "pos_deriv": vd,
                    **vis,
                }
                if mem_err:
                    rec["mem_error"] = mem_err
                else:
                    rec.update(smp)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                t_last = t_grab
                n += 1
                next_t += 1.0 / a.hz
                slp = next_t - time.monotonic()
                if slp > 0:
                    time.sleep(slp)
                else:
                    next_t = time.monotonic()
    finally:
        try:
            bridge.release()
        except Exception:
            pass
        try:
            bridge.shot(str(frames_dir / "end.png"))
        except Exception:
            pass
        try:
            bridge.close()
        except Exception:
            pass
        print("samples", n, "file", jsonl, "frames", frames_dir, flush=True)


if __name__ == "__main__":
    main()

