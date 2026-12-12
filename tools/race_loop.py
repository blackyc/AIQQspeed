"""比赛循环：只负责「开始游戏」之后的流程。

房间内其它操作（建房/选图/邀请）由人来做，本工具只做：
    房间 -> 点开始游戏 -> 跳舞/倒计时(持续刷键) -> 比赛(跑圈+录帧) -> ESC 回房间 -> 重复

输入走提权桥（ACE 只认提权合成输入），画面走 OBS 虚拟摄像头（1280x800 60fps）。

    python -m tools.race_loop --rounds 2 --lap 60
    python -m tools.race_loop --rounds 1 --lap 30 --record-hz 5
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import cv2

from qqracing.bridge.client import Bridge
from qqracing.game import window
from qqracing.race import BTN_CONFIRM, BTN_LEAVE, BTN_START
from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.obs import ObsGrabber
from qqracing.vision.ui import detect

DATA = Path(__file__).resolve().parent.parent / "data"


class Loop:
    def __init__(self, g: ObsGrabber, b: Bridge, out: Path, record_hz: float) -> None:
        self.g, self.b, self.out = g, b, out
        self.frames = out / "frames"
        self.frames.mkdir(parents=True, exist_ok=True)
        self.log = (out / "loop.jsonl").open("w", encoding="utf-8")
        self.n = 0
        self.t0 = time.monotonic()
        self._next = 0.0
        self.record_hz = record_hz
        self.prev: np.ndarray | None = None

    def ev(self, kind: str, **kw) -> None:
        rec = {"t": round(time.monotonic() - self.t0, 3), "kind": kind, **kw}
        self.log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.log.flush()
        print(f"[{rec['t']:7.2f}] {kind:<14} {kw if kw else ''}")

    def step(self, tag: str = ""):
        img = self.g.grab().image
        ph = detect(img, self.prev)
        self.prev = img
        self.n += 1
        el = time.monotonic() - self.t0
        if self.record_hz > 0 and el >= self._next:
            name = f"{self.n:06d}_{el:07.2f}_{ph.name}{('_' + tag) if tag else ''}.jpg"
            cv2.imwrite(str(self.frames / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            self._next = el + 1.0 / self.record_hz
        return img, ph

    def wait_room(self, timeout: float = 20.0) -> bool:
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            _, ph = self.step("wait_room")
            if ph.name == "room":
                return True
            time.sleep(1 / 30)
        return False

    def probe_menu(self) -> None:
        """只按 ESC 把菜单抓下来，不盲点 —— 用于标定「返回房间」按钮坐标。"""
        self.b.release()
        self.b.tap("ESC", 0.08)
        for i in range(6):
            time.sleep(0.25)
            img, ph = self.step(f"menu_probe{i}")
            cv2.imwrite(str(self.out / f"menu_probe_{i}.jpg"), img)
        self.ev("menu_probed", dir=str(self.out))
        self.b.tap("ESC", 0.08)   # 关掉菜单
        time.sleep(0.6)

    def leave_race(self, tries: int = 3) -> bool:
        """ESC -> 离开比赛 -> 确定，直到画面不再是比赛。"""
        for _ in range(tries):
            self.b.release()
            self.b.tap("ESC", 0.08)
            time.sleep(0.9)
            _, ph = self.step("menu")
            self.ev("menu_open", phase=str(ph))
            self.b.click(*BTN_LEAVE)
            time.sleep(0.9)
            self.b.click(*BTN_CONFIRM)
            time.sleep(2.2)
            _, ph = self.step("after_leave")
            if ph.name != "race":
                return True
        return False


def one_round(L: Loop, rnd: int, arm: float, lap: float, key: str,
              probe: bool = False) -> dict:
    b = L.b
    b.focus()
    b.release()

    # 若停在比赛/结算里，先退出来
    _, ph0 = L.step("pre")
    L.ev("pre", phase=str(ph0))
    if ph0.name == "race":
        L.leave_race()
        time.sleep(1.0)

    if not L.wait_room(20.0):
        L.ev("no_room", hint="请停在房间界面")
        return {"round": rnd, "ok": False, "reason": "not_in_room"}

    b.click(*BTN_START)
    t_click = time.monotonic()
    L.ev("click_start", xy=list(BTN_START))

    # 跳舞 + 倒计时：持续刷 keydown，直到出现比赛画面
    raced = False
    t_end = t_click + arm
    while time.monotonic() < t_end:
        b.release()
        b.keys([key])
        _, ph = L.step("arm")
        if ph.name == "race":
            raced = True
            break
        time.sleep(1 / 30)
    L.ev("race_detected" if raced else "arm_timeout", at=round(time.monotonic() - t_click, 2))
    if not raced:
        return {"round": rnd, "ok": False, "reason": "never_raced"}

    # 跑圈：持续喂键 + 录帧；完赛 / 卡死 / 超时 三种收尾
    t0 = time.monotonic()
    frames, lost, stuck, off_frames = 0, False, 0, 0
    while time.monotonic() - t0 < lap:
        b.keys([key])
        _, ph = L.step("race")
        frames += 1
        if ph.name == "race":
            off_frames = 0
            stuck = stuck + 1 if ph.motion < 0.8 else 0
            if stuck >= int(3 * 60):          # 连续 3s 画面基本不动 = 撞墙卡死
                L.ev("stuck", frames=frames)
                break
        else:
            off_frames += 1
            if off_frames >= int(1.5 * 60):   # 速度表消失 1.5s = 完赛/结算
                lost = True
                break
        time.sleep(1 / 60)
    b.release()
    L.ev("lap_end", frames=frames, secs=round(time.monotonic() - t0, 2),
         finish=lost, stuck=stuck >= int(3 * 60))

    if probe:
        L.probe_menu()
        return {"round": rnd, "ok": True, "frames": frames, "probe": True}
    ok = L.leave_race()
    L.ev("left", ok=ok)
    time.sleep(0.8)
    in_room = L.wait_room(15.0)
    L.ev("back_to_room", ok=in_room)
    return {"round": rnd, "ok": in_room, "frames": frames,
            "lap_secs": round(time.monotonic() - t0, 2), "lost": lost}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--arm", type=float, default=30.0, help="点开始后等待比赛出现的上限秒数")
    ap.add_argument("--lap", type=float, default=60.0, help="单圈最长跑动秒数")
    ap.add_argument("--key", default="UP")
    ap.add_argument("--record-hz", type=float, default=5.0, help="落盘帧率，0=不存")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--probe-menu", action="store_true", help="只抓 ESC 菜单，不盲点退出")
    a = ap.parse_args()

    enable_dpi_awareness()
    if not window.find_window():
        raise SystemExit("游戏未运行")
    run_id = a.run_id or time.strftime("%Y%m%d_%H%M%S")
    out = DATA / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)

    with ObsGrabber(backend="vcam", size=(1280, 800)) as g, Bridge() as b:
        (out / "meta.json").write_text(json.dumps(
            {"run_id": run_id, "rounds": a.rounds, "arm": a.arm, "lap": a.lap,
             "key": a.key, "record_hz": a.record_hz,
             "admin": b.info().get("is_admin")}, ensure_ascii=False, indent=2), encoding="utf-8")
        L = Loop(g, b, out, a.record_hz)
        res = []
        try:
            for r in range(1, a.rounds + 1):
                L.ev("round_begin", r=r)
                res.append(one_round(L, r, a.arm, a.lap, a.key,
                                     probe=a.probe_menu))
                L.ev("round_end", **res[-1])
        except KeyboardInterrupt:
            L.ev("interrupted")
        finally:
            try:
                b.release()
            except Exception:
                pass
            L.log.close()
        (out / "rounds.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n输出 {out}")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
