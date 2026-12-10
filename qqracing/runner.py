"""自动跑圈执行器：桥接取帧 + 策略出键，全程记录 JSONL。

安全：每帧检查 F12 / 失焦 / 中止；退出时无条件释放全部按键。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

from .bridge.client import Bridge

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


class Policy(Protocol):
    def __call__(self, frame: np.ndarray, t: float, state: dict) -> list[str]: ...


@dataclass
class RunResult:
    run_id: str
    duration: float
    frames: int
    keys_hist: list = field(default_factory=list)
    aborted: str | None = None


def run(
    policy: Policy,
    duration: float,
    fps: float = 30.0,
    record_frames: bool = False,
    run_id: str | None = None,
    warmup: float = 0.0,
    dump_every: float = 0.0,
) -> RunResult:
    run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
    out_dir = DATA / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    if record_frames:
        frames_dir.mkdir(exist_ok=True)
    log_path = out_dir / "run.jsonl"

    b = Bridge()
    b.connect()
    b.clear_stop()
    b.focus()
    state: dict = {}
    res = RunResult(run_id=run_id, duration=0.0, frames=0)
    period = 1.0 / fps if fps > 0 else 0.0
    t_start = time.monotonic()
    next_dump = 0.0
    try:
        with open(log_path, "w", encoding="utf-8") as fp:
            fp.write(json.dumps({"run_id": run_id, "fps": fps, "duration": duration}, ensure_ascii=False) + "\n")
            time.sleep(warmup)
            while True:
                el = time.monotonic() - t_start
                if el >= duration:
                    break
                frame, t = b.grab()
                keys = policy(frame, t, state)
                b.keys(keys)
                res.frames += 1
                if record_frames:
                    cv2.imwrite(str(frames_dir / f"{res.frames:05d}_{el:06.3f}.png"), frame)
                if dump_every and el >= next_dump:
                    cv2.imwrite(str(out_dir / f"key_{int(el):03d}.png"), frame)
                    next_dump += dump_every
                fp.write(
                    json.dumps(
                        {"f": res.frames, "t": round(el, 4), "keys": keys, **{k: state[k] for k in state if _plain(state[k])}},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                res.keys_hist.append((round(el, 4), keys))
                if period:
                    slack = period - (time.monotonic() - t - 0.0)
                    if slack > 0:
                        time.sleep(slack)
    except Exception as e:
        res.aborted = f"{type(e).__name__}: {e}"
    finally:
        try:
            b.release()
        except Exception:
            pass
        b.close()
        res.duration = time.monotonic() - t_start
        with open(out_dir / "summary.json", "w", encoding="utf-8") as fp:
            json.dump({"run_id": run_id, "frames": res.frames, "duration": round(res.duration, 3), "aborted": res.aborted}, fp, ensure_ascii=False, indent=2)
        if res.aborted:
            (out_dir / "aborted.txt").write_text(res.aborted, encoding="utf-8")
    return res


def _plain(v) -> bool:
    return isinstance(v, (int, float, str, bool, type(None)))


def policy_hold(keys: list[str]) -> Callable:
    ks = [k.upper() for k in keys]

    def _p(frame, t, state):
        return ks

    return _p


def policy_noop() -> Callable:
    return policy_hold([])
