"""重放人工演示的按键（v2 计划阶段 0.2）。

用途：判断「链路/时序」还是「模型」的问题——同一段演示按键，人按能过第一个弯，
程序重放若撞墙，说明问题在注入时序/采样粒度，不在网络。

用法：
    # 干跑：只打印时间轴与前 20 秒的按键，不注入（离线可测）
    python -m tools.replay_demo --demo demo5_021640 --dry

    # 真跑：先点开始，进入比赛后按演示时间轴注入
    python -m tools.replay_demo --demo demo5_021640 --auto-start --until 22

    # 慢放 0.5 倍观察
    python -m tools.replay_demo --demo demo5_021640 --auto-start --scale 0.5

安全：Ctrl+C / F12 / 失焦都会释放全部按键；结束必然 release_all。
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMOS = ROOT / "data" / "demos"


def load_rows(demo: Path) -> list[dict]:
    p = demo / "demo.jsonl"
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    rows.sort(key=lambda r: float(r.get("t", 0.0)))
    return rows


def find_anchor(rows: list[dict], mode: str = "go", rs_thr: float = 0.9, lead: float = 0.05) -> float:
    """时间轴原点（= 可以开始注入的时刻）。

    go    : 第一次按下油门 —— 实测这就是 GO（比赛画面出现后还有约 2.9s 倒计时）
    rs    : 第一条 rs>=阈值（比赛画面出现，含倒计时，通常要再等 ~2.9s）
    first : 第一条记录
    """
    if not rows:
        return 0.0
    if mode == "first":
        return float(rows[0].get("t", 0.0))
    if mode == "rs":
        for r in rows:
            if "rs" in r and float(r.get("rs") or 0.0) >= rs_thr:
                return max(0.0, float(r["t"]) - lead)
        return float(rows[0].get("t", 0.0))
    # 先找比赛画面出现（rs 高），再在其后找第一次踩油门 —— 加载阶段也可能按着油门
    t_rs = None
    for r in rows:
        if "rs" in r and float(r.get("rs") or 0.0) >= rs_thr:
            t_rs = float(r["t"])
            break
    for r in rows:
        t = float(r.get("t", 0.0))
        if t_rs is not None and t < t_rs:
            continue
        if r.get("accel"):
            return max(0.0, t - lead)
    return t_rs if t_rs is not None else float(rows[0].get("t", 0.0))


def dry_report(steps, end: float) -> str:
    from qqracing.replay import key_duty

    lines = [f"步骤数 {len(steps)}，覆盖 {steps[-1].t:.2f}s" if steps else "无步骤"]
    for s in steps:
        if s.t > end:
            break
        lines.append(f"  {s}")
    lines.append(f"\n[0,{end:.0f}s] 按键占空比: {key_duty(steps, min(end, steps[-1].t if steps else end))}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default="demo5_021640")
    ap.add_argument("--start", type=float, default=0.0, help="从锚点后的第几秒开始（默认 0=比赛起点）")
    ap.add_argument("--anchor", choices=["go", "rs", "first"], default="go",
                    help="时间轴原点：go=首次踩油门（=GO，默认），rs=比赛画面出现，first=第一条记录")
    ap.add_argument("--rs-thr", type=float, default=0.9)
    ap.add_argument("--until", type=float, default=None, help="到第几秒结束")
    ap.add_argument("--scale", type=float, default=1.0, help="时间缩放，<1 慢放")
    ap.add_argument("--hz", type=float, default=60.0, help="调度轮询频率")
    ap.add_argument("--dry", action="store_true", help="只打印计划，不注入")
    ap.add_argument("--auto-start", action="store_true", help="先在房间点开始游戏")
    ap.add_argument("--wait-race", type=float, default=40.0)
    ap.add_argument("--no-nitro", action="store_true", help="忽略 nitro（老演示没有该字段，默认已无）")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()

    from qqracing.replay import build_steps, span

    demo = Path(a.demo) if Path(a.demo).is_absolute() else DEMOS / a.demo
    if not (demo / "demo.jsonl").exists():
        raise SystemExit(f"找不到 {demo}/demo.jsonl")
    rows = load_rows(demo)
    include = None
    if a.no_nitro:
        include = ("accel", "brake", "left", "right", "drift", "item")
    t_first = float(rows[0].get("t", 0.0))
    anchor = find_anchor(rows, a.anchor, a.rs_thr)
    rel_start = (anchor - t_first) + a.start
    steps = build_steps(rows, start=rel_start, until=(None if a.until is None else rel_start + a.until),
                        scale=a.scale, include=include)
    if not steps:
        raise SystemExit("演示里没有可重放的步骤（时间窗为空？）")
    end = span(steps)
    print(f"{demo.name}: {len(rows)} 条记录 -> {len(steps)} 步，时长 {end:.2f}s，scale={a.scale}")
    print(f"锚点 t={anchor:.2f}s（{a.anchor}），首个动作 t={steps[0].t if steps else -1:.2f}s")

    if a.dry:
        print(dry_report(steps, end))
        return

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
        print("已点开始，等待进入比赛画面 ...")

    # 等比赛画面：用演示自带的 rs 只在有 rs 的录制里可靠，这里直接用视觉判别
    from qqracing.vision.obs import ObsGrabber
    from qqracing.vision.ui import detect

    grab = ObsGrabber(backend="vcam", size=(1280, 800))
    t_wait = time.monotonic() + a.wait_race
    t_race = None
    prev = None
    try:
        while time.monotonic() < t_wait:
            img = grab.grab().image
            ph = detect(img, prev)
            prev = img
            if ph.name == "race":
                t_race = time.monotonic()
                print(f"进入比赛（等待 {a.wait_race - (t_wait - t_race):.1f}s）")
                break
            time.sleep(0.1)
        if t_race is None:
            print("[警告] 超时未见比赛画面，仍按当前时刻开始")
    finally:
        grab.close()

    logf = open(a.log or (ROOT / "data" / "logs" / f"replay_{demo.name}_{time.strftime('%H%M%S')}.jsonl"), "w", encoding="utf-8")
    t0 = time.monotonic()
    period = 1.0 / max(1.0, a.hz)
    idx = 0
    applied: list[tuple[float, float, tuple[str, ...]]] = []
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
                applied.append((now - t0, s.t, s.keys))
                hold = s.keys
                last_send = now
                logf.write(json.dumps({"t": round(now - t0, 4), "plan_t": round(s.t, 4),
                                       "keys": list(s.keys), "late_ms": round((now - t0 - s.t) * 1000, 2)}) + "\n")
            idx += 1
        # 收尾：保持最后状态到 end，然后释放
        left = t0 + end - time.monotonic()
        if left > 0:
            time.sleep(min(left, 5.0))
    except KeyboardInterrupt:
        print("\n[中断]")
    finally:
        b.release()
        b.close()
        logf.close()

    lates = [(t - p) * 1000 for t, p, _ in applied]
    if lates:
        print(f"注入 {len(applied)} 次 | 延迟 中位 {statistics.median(lates):.1f}ms "
              f"p95 {sorted(lates)[int(0.95 * (len(lates) - 1))]:.1f}ms max {max(lates):.1f}ms")
    print(f"日志: {a.log or 'data/logs/replay_*.jsonl'}")


if __name__ == "__main__":
    main()
