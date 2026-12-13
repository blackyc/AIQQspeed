"""重放按键序列（v2 阶段 0.2）——两种数据源：

1) 老演示 demo.jsonl（20Hz 轮询，缺 nitro）
     python -m tools.replay_demo --demo demo5_021640 --auto-start --until 15

2) 内置录像提取的 60fps 键位（推荐，含 W/Shift 的真实时序）
     python -m tools.replay_demo --keys-json data/demos/kb_xxx/keys.jsonl --auto-start --until 15

只看一件事：计时开始后能不能顺利通过第一个弯。
安全：Ctrl+C / F12 / 失焦都会释放全部按键，结束必然 release_all。
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMOS = ROOT / "data" / "demos"
LOGS = ROOT / "data" / "logs"


def load_rows(demo: Path) -> list[dict]:
    rows = []
    for line in (demo / "demo.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    rows.sort(key=lambda r: float(r.get("t", 0.0)))
    return rows


def find_anchor(rows: list[dict], mode: str = "go", rs_thr: float = 0.9, lead: float = 0.05) -> float:
    """时间轴原点。go = 比赛画面出现后第一次踩油门（=GO）。"""
    if not rows:
        return 0.0
    if mode == "first":
        return float(rows[0].get("t", 0.0))
    t_rs = None
    for r in rows:
        if "rs" in r and float(r.get("rs") or 0.0) >= rs_thr:
            t_rs = float(r["t"])
            break
    if mode == "rs":
        return max(0.0, (t_rs if t_rs is not None else float(rows[0]["t"])) - lead)
    for r in rows:
        t = float(r.get("t", 0.0))
        if t_rs is not None and t < t_rs:
            continue
        if r.get("accel"):
            return max(0.0, t - lead)
    return t_rs if t_rs is not None else float(rows[0].get("t", 0.0))


def dry_report(steps, end: float, limit: float = 20.0) -> str:
    from qqracing.replay import key_duty

    lines = [f"步骤 {len(steps)} 个，覆盖 {end:.2f}s"]
    for s in steps:
        if s.t > limit:
            break
        lines.append(f"  {s}")
    lines.append("")
    lines.append(f"[0,{min(limit, end):.0f}s] 占空比: {key_duty(steps, min(limit, end))}")
    return "\n".join(lines)


def wait_race(b, timeout: float):
    from qqracing.vision.ui import detect

    t_end = time.monotonic() + timeout
    prev = None
    while time.monotonic() < t_end:
        img, _ = b.grab(scale=0.5)
        ph = detect(img, prev)
        prev = img
        if ph.name == "race":
            return time.monotonic(), ph
        time.sleep(0.12)
    return None, None


def run_steps(steps, end: float, a) -> None:
    from qqracing.bridge.client import Bridge
    from qqracing.game import window
    from qqracing.vision.capture import enable_dpi_awareness

    enable_dpi_awareness()
    hwnd = window.find_window()
    if not hwnd:
        raise SystemExit("游戏未运行")
    window.focus(hwnd)
    time.sleep(0.4)

    b = Bridge()
    b.connect()
    b.clear_stop()
    b.release()
    print(f"桥 admin={b.info().get('is_admin')} 前台={window.is_foreground(hwnd)}")

    if a.auto_start:
        from qqracing.race import BTN_START

        b.click(*BTN_START)
        print("已点开始，等待比赛画面 ...")

    t_race, ph = wait_race(b, a.wait_race)
    if t_race:
        print(f"进入比赛: {ph}")
    else:
        print("[警告] 未见比赛画面，仍按当前时刻开始")

    # 等 GO：以速度表读数 >5 为准（倒计时阶段为 0）。避免整套动作提前 3 秒。
    if a.wait_go > 0:
        from qqracing.vision.speed_ocr import load_templates, read_speed

        try:
            tpl = load_templates()
        except FileNotFoundError:
            tpl = None
        if tpl:
            # 倒计时阶段一直按住油门。GO 判据：先连续看到 3 帧速度=0（倒计时），
            # 之后第一次出现 v>=go_speed 才算起步（避免加载画面误读）。
            b.keys(["UP"])
            zeros = 0
            t_go_end = time.monotonic() + a.wait_go
            while time.monotonic() < t_go_end:
                img, _ = b.grab(scale=1.0)
                v = read_speed(img, tpl).value
                if v is not None and v == 0:
                    zeros += 1
                elif v is not None and v >= a.go_speed and zeros >= 3:
                    print(f"GO 检测：速度 {v} km/h（倒计时确认 {zeros} 帧，提前 {a.go_lead}s）")
                    break
                time.sleep(0.03)
            else:
                print("[警告] 未检测到起步，按当前时刻开始")

    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = a.log or LOGS / f"replay_{time.strftime('%H%M%S')}.jsonl"
    logf = open(log_path, "w", encoding="utf-8")
    t0 = time.monotonic() - getattr(a, "go_lead", 0.0)
    period = 1.0 / max(1.0, a.hz)
    idx = 0
    cap_dir = None
    if getattr(a, "capture_dir", None):
        cap_dir = ROOT / a.capture_dir
        cap_dir.mkdir(parents=True, exist_ok=True)
    next_cap = 0.0
    applied: list[tuple[float, float]] = []
    last_send = 0.0
    hold: tuple[str, ...] = ()
    try:
        while idx < len(steps):
            now = time.monotonic()
            target = t0 + steps[idx].t
            if now < target - 0.001:
                time.sleep(min(period, target - now))
                continue
            if not window.is_foreground(hwnd):
                window.focus(hwnd)
            s = steps[idx]
            if s.keys != hold or now - last_send >= 0.5:
                b.keys(list(s.keys))
                applied.append((now - t0, s.t))
                hold = s.keys
                last_send = now
                logf.write(json.dumps({"t": round(now - t0, 4), "plan_t": round(s.t, 4),
                                       "keys": list(s.keys),
                                       "late_ms": round((now - t0 - s.t) * 1000, 2)}) + "\n")
            idx += 1
            if cap_dir is not None and now - t0 >= next_cap:
                img, _ = b.grab(scale=1.0)
                from qqracing.vision.speed_ocr import read_speed

                v = read_speed(img).value
                import cv2

                cv2.imwrite(str(cap_dir / f"{int((now - t0) * 1000):06d}_{v if v is not None else 'x'}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 80])
                next_cap += 0.25
        left = t0 + end - time.monotonic()
        if left > 0:
            time.sleep(min(left, 5.0))
    except KeyboardInterrupt:
        print("\n[中断]")
    finally:
        b.release()
        b.shot(str(ROOT / "data" / "tmp" / "replay_end.png"))
        b.close()
        logf.close()

    lates = [(t - p) * 1000 for t, p in applied]
    if lates:
        print(f"注入 {len(applied)} 次 | 延迟 中位 {statistics.median(lates):.1f}ms max {max(lates):.1f}ms")
    print(f"日志 {log_path}")


def build_from_args(a):
    from qqracing.replay import build_steps, build_steps_from_keys, span

    if a.keys_json:
        krows = [json.loads(l) for l in Path(a.keys_json).read_text(encoding="utf-8").splitlines() if l.strip()]
        steps = build_steps_from_keys(krows, scale=a.scale, until=a.until)
        return steps, span(steps), Path(a.keys_json).name, "锚点=首次油门"

    demo = Path(a.demo) if Path(a.demo).is_absolute() else DEMOS / a.demo
    if not (demo / "demo.jsonl").exists():
        raise SystemExit(f"找不到 {demo}/demo.jsonl")
    rows = load_rows(demo)
    include = ("accel", "brake", "left", "right", "drift", "item") if a.no_nitro else None
    t_first = float(rows[0].get("t", 0.0))
    anchor = find_anchor(rows, a.anchor, a.rs_thr)
    rel_start = (anchor - t_first) + a.start
    steps = build_steps(rows, start=rel_start,
                        until=(None if a.until is None else rel_start + a.until),
                        scale=a.scale, include=include)
    return steps, span(steps), demo.name, f"锚点 {anchor:.2f}s({a.anchor})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default="demo5_021640")
    ap.add_argument("--keys-json", default=None, help="60fps 键位文件（优先）")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--anchor", choices=["go", "rs", "first"], default="go")
    ap.add_argument("--rs-thr", type=float, default=0.9)
    ap.add_argument("--until", type=float, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--hz", type=float, default=60.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--auto-start", action="store_true")
    ap.add_argument("--wait-race", type=float, default=40.0)
    ap.add_argument("--wait-go", type=float, default=8.0, help="等 GO（速度>5）的秒数上限，0=不等")
    ap.add_argument("--go-speed", type=float, default=2.0,
                    help="判定起步的速度阈值（越小越贴近真实 GO；>5 会晚 ~0.4s）")
    ap.add_argument("--go-lead", type=float, default=0.15,
                    help="GO 提前量(秒)：速度>5 比真正起步晚约 0.4s，用它把时间轴前移")
    ap.add_argument("--no-nitro", action="store_true")
    ap.add_argument("--log", default=None)
    ap.add_argument("--capture-dir", default=None, help="每 0.25s 存一帧（诊断用）")
    a = ap.parse_args()

    steps, end, src, note = build_from_args(a)
    if not steps:
        raise SystemExit("没有可重放的步骤")
    print(f"{src}: {len(steps)} 步，时长 {end:.2f}s，scale={a.scale}，{note}")

    if a.dry:
        print(dry_report(steps, end))
        return
    run_steps(steps, end, a)


if __name__ == "__main__":
    main()
