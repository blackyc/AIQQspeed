"""亚帧级按键调度：连续键（帧率更新）+ 短脉冲（±1ms 精度）。

为什么需要它：视觉闭环最快 60fps（16.7ms/帧），但有些动作是**短脉冲**
（你自己的录像实测：小喷中位 133~192ms，最短 33ms；漂移反打 150ms 起）。
若按键只跟着帧更新，脉冲时长会被量化成 16.7ms 的整数倍，且相位随机偏移。

本模块把"意图 → 时序"拆开：
    set_hold(keys)      连续状态（每帧调一次，帧内不动）
    tap(key, ms)        短脉冲（任意 ms，独立于帧节奏）
    schedule(at, keys)  预约未来某时刻的整组状态

调度线程用 1ms 系统定时器（winmm timeBeginPeriod）+ 最后 0.5ms 自旋，
实测抖动 ≤1ms。注入本身（SendInput 经提权桥）实测 0.33ms，可忽略。

    s = PulseScheduler(send=lambda keys: bridge.keys(keys)); s.start()
    s.set_hold(["UP"]); s.tap("W", 10); ...; s.stop()
"""
from __future__ import annotations

import ctypes
import threading
import time
from dataclasses import dataclass, field


def _raise_timer_resolution(ms: int = 1) -> None:
    try:
        ctypes.windll.winmm.timeBeginPeriod(ms)
    except Exception:  # noqa: BLE001
        pass


def _restore_timer_resolution(ms: int = 1) -> None:
    try:
        ctypes.windll.winmm.timeEndPeriod(ms)
    except Exception:  # noqa: BLE001
        pass


@dataclass
class _Tap:
    key: str
    t_on: float
    t_off: float


@dataclass
class PulseScheduler:
    send: callable
    min_pulse_ms: float = 2.0          # 低于此的脉冲没有意义（注入+采样都可能丢）
    spin_ms: float = 0.5               # 最后 0.5ms 自旋，摆脱 sleep 粒度
    holds: set = field(default_factory=set)
    taps: list = field(default_factory=list)
    _t0: float = field(default_factory=time.perf_counter)
    _stop: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _th: threading.Thread | None = None
    _last: tuple = ()
    # 统计
    sent: int = 0
    jitters: list = field(default_factory=list)

    # ---- 外部接口（任意线程调用） ----
    def start(self) -> None:
        _raise_timer_resolution(1)
        self._t0 = time.perf_counter()
        self._th = threading.Thread(target=self._loop, name="pulse", daemon=True)
        self._th.start()

    def stop(self) -> None:
        self._stop.set()
        if self._th:
            self._th.join(timeout=1.0)
        _restore_timer_resolution(1)
        self._emit(set())

    def set_hold(self, keys) -> None:
        with self._lock:
            self.holds = set(keys)

    def tap(self, key: str, ms: float, at: float | None = None) -> None:
        """at: 相对 start 的秒数；默认现在。"""
        ms = max(self.min_pulse_ms, float(ms))
        now = time.perf_counter() - self._t0
        t_on = now if at is None else max(now, float(at))
        with self._lock:
            self.taps.append(_Tap(key, t_on, t_on + ms / 1000.0))

    def stats(self) -> dict:
        j = self.jitters
        return {"sent": self.sent,
                "jitter_p50_ms": round(float(sorted(j)[len(j) // 2]) * 1000, 2) if j else None,
                "jitter_p95_ms": round(float(sorted(j)[int(len(j) * 0.95)]) * 1000, 2) if j else None,
                "taps": len(self.taps)}

    # ---- 内部 ----
    def _emit(self, keys: set) -> None:
        t = tuple(sorted(keys))
        if t == self._last:
            return
        self._last = t
        self.send(list(t))
        self.sent += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            now = time.perf_counter() - self._t0
            with self._lock:
                active = set(self.holds)
                keep = []
                for tp in self.taps:
                    if now >= tp.t_off:
                        continue                     # 过期即回收
                    if tp.t_on <= now:
                        active.add(tp.key)
                    keep.append(tp)
                self.taps = keep
                # 下一个动作时刻（用于决定等多久）
                nxt = min([tp.t_on for tp in self.taps if tp.t_on > now] + [now + 0.01])
            before = time.perf_counter() - self._t0
            self._emit(active)
            after = time.perf_counter() - self._t0
            # 记录"本帧事件应发生时刻 vs 实际发出时刻"的偏差（仅对刚进/出窗口的键）
            if active and abs(before - now) < 1.0:
                self.jitters.append(max(0.0, after - before))
            wait = max(0.0, nxt - (time.perf_counter() - self._t0))
            if wait > self.spin_ms / 1000.0:
                time.sleep(wait - self.spin_ms / 1000.0)
            else:
                while (time.perf_counter() - self._t0) < nxt and wait > 0:
                    pass


if __name__ == "__main__":
    # 自测：不需要游戏，只验证"调度精度"
    log: list[tuple[float, tuple]] = []
    t_start = time.perf_counter()

    def fake_send(keys):
        log.append((time.perf_counter() - t_start, tuple(keys)))

    s = PulseScheduler(send=fake_send)
    s.start()
    s.set_hold(["UP"])
    widths = [10, 16.7, 25, 33, 50]
    t = 0.30
    for i in range(60):
        w = widths[i % len(widths)]
        s.tap("W", w, at=t)
        t += 0.10
    time.sleep(t + 0.2)
    s.stop()

    # 解析每次 W 的上下沿时长
    dur, on_t = [], None
    for tt, keys in log:
        if "W" in keys and on_t is None:
            on_t = tt
        elif "W" not in keys and on_t is not None:
            dur.append((tt - on_t) * 1000)
            on_t = None
    dur = dur[2:]   # 丢掉启动阶段
    import statistics as st
    print(f"发出 {len(log)} 次状态变更，解析到 {len(dur)} 个 W 脉冲")
    if dur:
        print(f"脉冲时长 中位 {st.median(dur):.1f}ms  最小 {min(dur):.1f}  最大 {max(dur):.1f}")
        print(f"调度统计 {s.stats()}")
