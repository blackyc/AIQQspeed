"""自进化闭环：跑一圈 -> 记圈速 -> 达标才留数据 -> 重训 -> 下一代。

判定规则（按用户设定）：圈速 <= 最快成绩 + 1.0s 才保存并参与反向学习，否则删帧。
不看碰撞、不看过程，只认圈速——碰撞也可能换来更快路线。

    python -m tools.evolve --rounds 5 --auto-start
    python -m tools.evolve --rounds 1 --model data/models/bc_xxx.pt --auto-start
    python -m tools.evolve --calibrate 30.97     # 用人工圈校准计时偏移
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from qqracing.bc.data import ACTION_KEYS, ACTIONS
from qqracing.bridge.client import Bridge
from qqracing.game import window
from qqracing.lap import LapTimer
from qqracing.race import BTN_START
from qqracing.vision.capture import enable_dpi_awareness
from qqracing.vision.obs import ObsGrabber
from qqracing.vision.ui import race_score
from tools.train_bc import BCNet

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DEMOS = DATA / "demos"
BEST = DATA / "best.json"


def load_best() -> dict:
    if BEST.exists():
        return json.loads(BEST.read_text(encoding="utf-8"))
    return {"best": None, "note": "人工记录 00'30\"97 作为起点参考"}


def save_best(d: dict) -> None:
    BEST.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def latest_model() -> Path | None:
    ms = sorted((DATA / "models").glob("bc_*.pt"), key=lambda p: p.stat().st_mtime)
    return ms[-1] if ms else None


START_BOOST_SECS = 1.2   # 起步交给规则的时长，之后交模型


def run_once(net, dev, ck, cap, bridge, out: Path, secs: float, save_hz: float,
             size: tuple[int, int], hwnd: int | None = None,
             nitro_key: str = "W", use_boost: bool = True, opts=None) -> dict:
    if opts is not None:
        class _A:
            steer_thr = getattr(opts, "steer_thr", 0.35)
            drift_thr = getattr(opts, "drift_thr", 0.80)
            no_drift = getattr(opts, "no_drift", False)
            drift_hold = getattr(opts, "drift_hold", 0.30)
            drift_cool = getattr(opts, "drift_cool", 0.50)
            no_boost = getattr(opts, "no_boost", False)
        a = _A()
    else:
        class _A2:
            steer_thr = 0.35
            drift_thr = 0.80
            no_drift = False
            drift_hold = 0.30
            drift_cool = 0.50
            no_boost = False
        a = _A2()
    """开一圈：等 HUD 出现 -> 推理驱动 -> 等 HUD 消失。"""
    w, h = size
    win = ck["args"]["window"]
    offsets = ck["args"].get("offsets")
    use_mask = ck["args"].get("in_ch", 0) == 4 * (len(offsets) if offsets else win)
    seg = None
    if use_mask:
        from ultralytics import YOLO

        seg = YOLO(str(ROOT / "runs" / "segment" / "labeling" / "runs" / "seg_v2" / "weights" / "best.pt"))
        print("掩码通道已启用（seg_v2）")
    need = win if not offsets else max(abs(o) for o in offsets) + 1
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    log = open(out / "demo.jsonl", "w", encoding="utf-8")

    timer = LapTimer.load()
    hold: list[str] = []
    last_send = 0.0
    prev_img = None
    still_since = 0.0
    resets = 0
    last_reset = 0.0
    prev_drift = False
    drift_until = 0.0
    drift_cool = 0.0
    boosts = 0
    armed = False
    # 训练帧率 20Hz、驱动帧率 60Hz：窗口必须按 20Hz 采样，否则时间轴被压缩 3 倍
    win_buf: list = []
    last_push = 0.0
    push_cap = need
    n = 0
    next_shot = 0.0
    t0 = time.time()
    while time.time() - t0 < secs:
        fr = cap.latest()
        if len(fr) < win:
            time.sleep(0.01)
            continue
        img = fr[-1]
        if not window.is_foreground(hwnd):
            window.focus(hwnd)
        state = timer.update(img)
        if state == "finished":
            break
        if state == "wait":
            time.sleep(0.01)
            continue

        # ---- 起步规则：不学模型，直接踩油门 + 精准喷一次 ----
        # 起步点飘是毫秒级时机，BC 学不到，交给固定规则更稳。
        since_go = time.monotonic() - (timer.t_go or time.monotonic())
        if use_boost and since_go < START_BOOST_SECS:
            try:
                bridge.keys(["UP"])
                if 0.30 < since_go < 0.42:      # 起步喷窗口
                    bridge.tap(nitro_key, 0.06)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1 / 60)
            continue

        # 卡墙判定：画面几乎不动持续 2.5s -> 按 R 复位到地图中间
        gimg = cv2.cvtColor(img[100:520, 300:1000], cv2.COLOR_BGR2GRAY)
        moved = prev_img is not None and prev_img.shape == gimg.shape and \
            float(cv2.absdiff(gimg, prev_img).mean()) > 4.0
        if moved:
            armed = True          # 见到过明显位移，之后才允许判定卡墙
        # 复位后冷却：刚按 R 完，车可能还在原地/重新起步，这段时间不判定卡墙
        if armed and time.monotonic() - last_reset < 4.0:
            still_since = 0.0
            prev_img = gimg
            armed = False
        if armed and prev_img is not None and prev_img.shape == gimg.shape:
            if float(cv2.absdiff(gimg, prev_img).mean()) < 1.8:
                if still_since == 0.0:
                    still_since = time.monotonic()
                elif time.monotonic() - still_since > 2.0:
                    try:
                        bridge.release()
                        bridge.tap("R", 0.06)
                        resets += 1
                        last_reset = time.monotonic()
                        armed = False
                    except Exception as e:  # noqa: BLE001
                        if resets == 0:
                            print(f"  [复位不可用] {e} —— 桥是旧版本，重启桥后才有 R 键")
                        still_since = time.monotonic()
                        time.sleep(0.5)
                        continue
                    still_since = 0.0
                    print(f"  [复位] 卡墙 {resets} 次")
                    time.sleep(0.6)
            else:
                still_since = 0.0
        prev_img = gimg

        now_m = time.monotonic()
        if now_m - last_push >= 1.0 / 20.0:
            small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            msk = np.zeros((h, w), np.uint8)
            if seg is not None:
                r0 = seg.predict(img, imgsz=640, conf=0.25, verbose=False, device=0)[0]
                if r0.masks is not None and len(r0.masks) > 0:
                    mm = (r0.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8)
                    msk = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
            win_buf.append((small, msk))
            win_buf = win_buf[-push_cap:]
            last_push = now_m
        if len(win_buf) < need:
            time.sleep(1 / 60)
            continue
        if offsets:
            base = len(win_buf) - 1
            pick = [win_buf[max(0, min(base, base + o))] for o in offsets]
        else:
            pick = win_buf[-win:]
        if use_mask:
            x = np.empty((h, w, 4 * len(pick)), np.uint8)
            for k, (fr_img, fr_msk) in enumerate(pick):
                x[:, :, k * 4:k * 4 + 3] = cv2.cvtColor(fr_img, cv2.COLOR_BGR2RGB)
                x[:, :, k * 4 + 3] = fr_msk * 255
        else:
            x = np.concatenate([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in pick], axis=2)
        ft_t = None
        if getattr(net, "n_feat", 0) == 4:
            from qqracing.vision.road_state import road_state
            st = road_state(pick[-1][1])
            ft_t = torch.from_numpy(st[None, :]).float().to(dev)
        with torch.no_grad():
            xt = torch.from_numpy(x).permute(2, 0, 1).float().div(255).unsqueeze(0).to(dev)
            prob = torch.sigmoid(net(xt, ft_t)).squeeze(0).cpu().numpy()
        # ---- 推理后处理：更灵敏的方向 + 漂移门槛/最短保持/冷却 ----
        p_acc, p_nit, p_brk, p_left, p_right, p_drift, p_item = [float(x) for x in prob]
        now_t = time.monotonic()
        keys: list[str] = []
        if p_acc >= 0.5:
            keys.append("UP")
        if p_brk >= 0.6:
            keys.append("DOWN")
        # 方向：谁大听谁的，二选一，阈值低一点更跟手
        if p_left >= a.steer_thr or p_right >= a.steer_thr:
            if p_left >= p_right:
                keys.append("LEFT")
            else:
                keys.append("RIGHT")
        # 漂移：高阈值 + 最短保持 + 冷却，避免"一触发就漂 / 松了停不下来"
        drifting = now_t < drift_until
        if not a.no_drift:
            if drifting:
                # 最短保持时间到了 + 模型也不想漂 -> 松
                if now_t >= drift_until and p_drift < 0.5:
                    drifting = False
            elif p_drift >= a.drift_thr and now_t > drift_cool:
                drift_until = now_t + a.drift_hold
                drifting = True
        if drifting:
            keys.append("SHIFT")
        if (not drifting) and prev_drift:
            drift_cool = now_t + a.drift_cool

        # 给外部可视化（key_hud）写一份推理状态
        try:
            _st = ROOT / "data" / "state"
            _st.mkdir(parents=True, exist_ok=True)
            (_st / "keys.json").write_text(
                json.dumps({"t": round(time.time(), 3), "prob": [round(float(x), 3) for x in prob],
                            "keys": keys, "t_race": round(time.time() - t0, 2)}, ensure_ascii=False),
                encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        if "UP" not in keys and prob[0] >= 0.30:      # 低阈值兜底：别让车完全没动力
            keys.append("UP")

        # 小喷规则：漂移结束的瞬间按 W（不松 ↑）——旧数据没有 nitro 标签，用规则兜底
        drift_now = "SHIFT" in keys
        if use_boost and prev_drift and not drift_now:
            try:
                bridge.tap("W", 0.06)
                boosts += 1
            except Exception:  # noqa: BLE001
                pass
        prev_drift = drift_now

        if keys != hold or time.monotonic() - last_send > 0.5:
            try:
                bridge.keys(keys)
                hold, last_send = keys, time.monotonic()
            except Exception:  # noqa: BLE001
                window.focus(window.find_window())
        el = time.time() - t0
        if el >= next_shot:
            save_img = img   # 存原分辨率，供后续 detect / 掩码 / 复盘使用
            name = f"{n:06d}_{el:07.2f}.jpg"
            cv2.imwrite(str(frames_dir / name), save_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            log.write(json.dumps({"t": round(el, 3), "f": name,
                                  **{act: int(key in keys) for act, key in ACTION_KEYS.items()}}) + "\n")
            n += 1
            next_shot = el + 1.0 / save_hz
    log.close()
    try:
        bridge.release()
    except Exception:  # noqa: BLE001
        pass
    return {"lap": timer.lap_time, "raw": timer.raw, "frames": n,
            "secs": round(time.time() - t0, 1), "resets": resets, "boosts": boosts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--model", default=None)
    ap.add_argument("--secs", type=float, default=240, help="单圈最长时间上限")
    ap.add_argument("--save-hz", type=float, default=20)
    ap.add_argument("--auto-start", action="store_true")
    ap.add_argument("--calibrate", type=float, default=None, help="用游戏内成绩校准计时偏移")
    ap.add_argument("--retrain-after", type=int, default=1, help="保存几圈后重训一次")
    ap.add_argument("--steer-thr", type=float, default=0.35, help="左右方向触发阈值（越低越灵敏）")
    ap.add_argument("--drift-thr", type=float, default=0.80, help="漂移触发阈值")
    ap.add_argument("--no-drift", action="store_true", help="禁用漂移（简单图先不漂）")
    ap.add_argument("--no-boost", action="store_true", help="禁用喷气(W)")
    ap.add_argument("--drift-hold", type=float, default=0.30, help="漂移最短按住时长(s)")
    ap.add_argument("--drift-cool", type=float, default=0.50, help="漂移后冷却(s)")
    ap.add_argument("--relax", type=float, default=1.0,
                    help="达标放宽秒数。新手期给大值（如 60）先囤数据，再逐步收紧到 1.0")
    a = ap.parse_args()

    enable_dpi_awareness()
    if not window.find_window():
        raise SystemExit("游戏未运行")

    if a.calibrate is not None:
        lt = LapTimer.load()
        print(f"当前 offset {lt.offset}s。请人工跑一圈，然后：")
        print(f"  python -m tools.evolve --calibrate <你刚跑出的游戏成绩(秒)>")
        print("本模式只做被动计时，不注入任何输入。")
        from tools.drive_bc import Capture as _Cap

        c = _Cap()
        c.start()
        time.sleep(1.2)
        print("等待 HUD 出现 ...（现在去跑）")
        t = LapTimer.load()
        t0 = time.time()
        while time.time() - t0 < 300:
            fr = c.latest()
            if fr:
                st = t.update(fr[-1])
                if st == "finished":
                    break
            time.sleep(1 / 60)
        c.close()
        if t.raw is None:
            raise SystemExit("没测到完整一圈")
        off = t.raw - a.calibrate
        t.save_offset(off)
        print(f"原始 {t.raw:.2f}s | 游戏 {a.calibrate:.2f}s | 偏移 {off:.2f}s 已保存")
        return

    mp = Path(a.model) if a.model else latest_model()
    if mp is None:
        raise SystemExit("没有模型，先跑 tools/train_bc.py")
    ck = torch.load(mp, map_location="cuda" if torch.cuda.is_available() else "cpu")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    in_ch = ck["args"].get("in_ch", 3 * ck["args"]["window"])
    n_feat = ck["args"].get("n_feat", 0)
    net = BCNet(in_ch=in_ch, n_out=len(ACTIONS), width=ck["args"]["width"], n_feat=n_feat)
    net.load_state_dict(ck["model"])
    net = net.to(dev).eval()
    size = tuple(ck["args"].get("size", (160, 90)))
    print(f"模型 {mp.name} | 输入 {size} | window {ck['args']['window']}")

    best = load_best()
    print(f"当前最快 {best.get('best')} (来源 {best.get('by', '-')})")

    gen = time.strftime("%Y%m%d_%H%M%S")
    obs = ObsGrabber(backend="vcam", size=(1280, 800))
    obs.close()
    from tools.drive_bc import Capture

    cap = Capture()
    cap.start()
    time.sleep(1.2)

    b = Bridge()
    b.connect()
    b.clear_stop()
    kept: list[dict] = []
    try:
        for r in range(1, a.rounds + 1):
            print(f"\n===== 第 {r}/{a.rounds} 圈 =====")
            if a.auto_start:
                hwnd = window.find_window()
                for attempt in range(5):
                    window.focus(hwnd)
                    time.sleep(0.3)
                    b.click(*BTN_START)
                    print(f"已点开始（第{attempt + 1}次），等待 HUD ...")
                    t_chk = time.time()
                    started = False
                    while time.time() - t_chk < 22:
                        if not window.is_foreground(hwnd):
                            window.focus(hwnd)
                        fr = cap.latest()
                        if fr and race_score(fr[-1]) > 0.8:
                            started = True
                            break
                        time.sleep(0.2)
                    if started:
                        print("已进入比赛画面")
                        break
            out = DEMOS / f"demo_sp_{gen}_{r:02d}"
            res = run_once(net, dev, ck, cap, b, out, a.secs, a.save_hz, size,
                           window.find_window(), use_boost=not a.no_boost, opts=a)
            lap = res["lap"]
            print(f"圈速 {lap if lap is None else round(lap, 2)}s | 原始 {res['raw']}s | "
                  f"帧 {res['frames']} | 用时 {res['secs']}s | 复位 {res.get('resets', 0)}次 | 小喷 {res.get('boosts', 0)}次")

            keep = (lap is not None and (best.get("best") is None or lap <= best["best"] + a.relax)) \
                or (lap is None and a.relax >= 10)
            if keep:
                kept.append({"run": out.name, "lap": lap})
                print(f"[保留] {('圈速 %.2fs' % lap) if lap else '未跑完(经验样本)'}"
                      f"（最快 {best.get('best')} +{a.relax}s 内）")
                if lap is not None and (best.get("best") is None or lap < best["best"]):
                    best.update({"best": round(lap, 2), "by": out.name})
                    save_best(best)
                    print(f"[新纪录] {best['best']}s")
            else:
                rejected = DATA / "demos_rejected"
                rejected.mkdir(parents=True, exist_ok=True)
                try:
                    if out.exists():
                        out.rename(rejected / out.name)
                    print(f"[丢弃] 未达标 -> {rejected.name}/{out.name}")
                except Exception as e:  # noqa: BLE001
                    print(f"[丢弃失败] {e}（数据先留在原地）")

            # 回到房间：ESC -> 离开 -> 确定
            b.release()
            b.tap("ESC", 0.08)
            time.sleep(1.2)
            b.click(764, 403)      # 离开比赛
            time.sleep(1.2)
            b.click(543, 505)      # 确定
            time.sleep(4.0)        # 回房间要时间，判太早会重复退出->掉回大厅
            fr = cap.latest()
            if fr and race_score(fr[-1]) > 0.5:
                print("[警告] 仍在比赛中，再退一次")
                b.release()
                b.tap("ESC", 0.08)
                time.sleep(1.2)
                b.click(764, 403)
                time.sleep(1.2)
                b.click(543, 505)
                time.sleep(3.0)
            b.clear_stop()

            if kept and len(kept) % a.retrain_after == 0:
                print("[重训] 用累积数据更新模型 ...")
                import subprocess
                import sys

                subprocess.run([sys.executable, "-m", "tools.train_bc", "--epochs", "60",
                                "--size", f"{size[0]}x{size[1]}", "--width",
                                str(ck["args"]["width"]), "--skip-start", "1.0"],
                               cwd=str(ROOT), check=False)
    finally:
        try:
            b.release()
            b.close()
        except Exception:  # noqa: BLE001
            pass
        cap.close()

    print("\n本轮保留:", json.dumps(kept, ensure_ascii=False))
    print("最快:", best)


if __name__ == "__main__":
    main()
