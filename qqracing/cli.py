"""命令行入口：probe / shot / keys / smoke / recon。"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .controller.keyboard import KeyboardController, SafetyAbort
from .game import window
from .vision.capture import Grabber, enable_dpi_awareness

enable_dpi_awareness()

ROOT = Path(__file__).resolve().parent.parent
CAP = ROOT / "data" / "captures"
LOG = ROOT / "data" / "logs"


def _target(require_focus: bool = True) -> tuple[int, int]:
    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("未找到 QQ飞车 窗口")
    if require_focus and not window.focus(hwnd):
        raise SystemExit("无法把游戏窗口切到前台，请手动点击一下游戏窗口后重试")
    return hwnd, window.window_pid(hwnd)


def cmd_probe(_):
    hwnd = window.find_window()
    if not hwnd:
        print("WINDOW: NOT FOUND")
        return 1
    info = window.describe(hwnd)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


def cmd_shot(args):
    hwnd, _ = _target(require_focus=False)
    g = Grabber(hwnd)
    CAP.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    frames = []
    for i in range(args.count):
        f = g.grab()
        p = CAP / f"{stamp}_{i:03d}.png"
        from .vision.capture import save

        save(f, str(p))
        frames.append(str(p))
        if args.interval:
            time.sleep(args.interval)
    print(json.dumps({"frames": frames, "box": g.box.__dict__ if g.box else None}, ensure_ascii=False))
    g.close()
    return 0


def cmd_keys(args):
    hwnd, _ = _target()
    kb = KeyboardController()
    seq = [k.strip().upper() for k in args.keys.split(",") if k.strip()]
    print(f"focus={window.is_foreground(hwnd)} keys={seq} hold={args.hold}ms")
    time.sleep(args.delay)
    kb.set_keys(seq)
    time.sleep(args.hold / 1000.0)
    kb.release_all()
    print(f"released, pressed={kb.pressed}, sent={kb.sent_count}")
    return 0


def cmd_recon(args):
    """采集一批比赛画面：按住指定键 sequence 秒，期间持续抓帧 + 记录时间戳。"""
    hwnd, _ = _target()
    kb = KeyboardController()
    g = Grabber(hwnd)
    CAP.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = CAP / f"recon_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    seq = [k.strip().upper() for k in args.keys.split(",") if k.strip()]
    records = []
    t0 = time.monotonic()
    try:
        time.sleep(args.delay)
        kb.set_keys(seq)
        i = 0
        while time.monotonic() - t0 < args.duration:
            kb.check_safety(hwnd)
            f = g.grab()
            from .vision.capture import save

            save(f, str(run_dir / f"{i:05d}.png"))
            records.append({"i": i, "t": round(f.t - t0, 4), "keys": list(kb.pressed)})
            i += 1
            if args.fps:
                el = (i / args.fps) - (time.monotonic() - t0)
                if el > 0:
                    time.sleep(el)
    except SafetyAbort as e:
        print("ABORT:", e)
    finally:
        kb.release_all()
        g.close()
        with open(LOG / f"{stamp}_recon.jsonl", "w", encoding="utf-8") as fp:
            fp.write(json.dumps({"keys": seq, "duration": args.duration, "delay": args.delay}, ensure_ascii=False) + "\n")
            for r in records:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"frames": len(records), "dir": str(run_dir), "keys": seq}, ensure_ascii=False))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qqracing")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("probe").set_defaults(func=cmd_probe)

    s = sub.add_parser("shot")
    s.add_argument("--count", type=int, default=1)
    s.add_argument("--interval", type=float, default=0.0)
    s.set_defaults(func=cmd_shot)

    s = sub.add_parser("keys")
    s.add_argument("--keys", default="UP")
    s.add_argument("--hold", type=int, default=200)
    s.add_argument("--delay", type=float, default=0.5)
    s.set_defaults(func=cmd_keys)

    s = sub.add_parser("recon")
    s.add_argument("--keys", default="UP")
    s.add_argument("--duration", type=float, default=6.0)
    s.add_argument("--delay", type=float, default=0.3)
    s.add_argument("--fps", type=float, default=0.0)
    s.set_defaults(func=cmd_recon)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
