"""把回放面板解出的按键**按物理约束清洗**，并用画面做交叉验证。

为什么不直接信任面板：位置/配色/闪烁三重噪声（见 docs/审计报告-2026-12-14.md §7）。
但三段先验是硬的，可以把噪声压到可用：
    1. 老街管道是右手环线 -> 不漂时不出现 ←（漂移反打才出现）
    2. 本图不用刹车（↓ 位误触发丢弃）
    3. 道具/氮气(Ctrl) 位在四段里都有 0.3 左右恒亮误判 -> 该位不可用，丢弃
    4. 漂移段 >=100ms（更短的是闪烁）

验证（关键）：若 RIGHT 标签为真，则车向右转 -> 路面向画面左侧移动 -> e 变小。
用掩码算 e(t)，与 RIGHT 做互相关/滞后相关，相关性应显著为负。
相关性不过关 -> 说明标签是噪声，不进训练集。

    python -m tools.clean_panel_labels --runs ref_3097 ref_3613 --validate
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np

from qqracing.vision.keypanel import calibrate, read_keys, repair, used_keys

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "data" / "demos"
ACTIONS = ["accel", "nitro", "brake", "left", "right", "drift", "item"]
VIDEO = {  # 数据集名 -> 源视频
    "ref_3097": "2026-12-13 13-56-07.mkv",
    "ref_3126": "2026-12-14 20-13-58.mkv",
    "ref_3365": "2026-12-14 20-11-51.mkv",
    "ref_3613": "2026-12-14 20-12-47.mkv",
}
DROP = {"DOWN", "CTRL"}          # 本图不用刹车 / 道具位不可靠


def road_offset(mask: np.ndarray) -> float:
    """近端（画面下 35%）路面中心相对画面中线的偏移，归一到 [-1,1]。"""
    h, w = mask.shape[:2]
    band = mask[int(h * 0.62):int(h * 0.92)]
    cols = np.nonzero(band.any(axis=0))[0]
    if len(cols) < 8:
        return np.nan
    return float((cols.min() + cols.max()) / 2.0 / w - 0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["ref_3097", "ref_3126", "ref_3365", "ref_3613"])
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--stride", type=int, default=3, help="验证时抽帧步长")
    a = ap.parse_args()

    report = {}
    for name in a.runs:
        vpath = ROOT.parent.parent / "Videos" / VIDEO[name]  # 兼容默认位置
        if not vpath.exists():
            vpath = Path("C:/Users/tabe/Videos") / VIDEO[name]
        thr = calibrate(str(vpath))
        keep = set(used_keys(thr)) - DROP

        cap = cv2.VideoCapture(str(vpath))
        raw = []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            raw.append([k for k in read_keys(img, thr) if k in keep])
        cap.release()
        raw = repair(raw)

        # 先验 1：不漂时不出现 LEFT（漂移反打）
        fixed, dropped_left = [], 0
        for fr in raw:
            s = set(fr)
            if "LEFT" in s and "SHIFT" not in s:
                s.discard("LEFT")
                dropped_left += 1
            fixed.append(sorted(s))

        # 漂移段时长过滤（<100ms 视为闪烁）
        fps = 60.0
        min_len = int(0.1 * fps)
        out = [set() for _ in fixed]
        i, n = 0, len(fixed)
        drift_segs = []
        while i < n:
            if "SHIFT" not in fixed[i]:
                out[i] |= set(fixed[i])
                i += 1
                continue
            j = i
            while j < n and "SHIFT" in fixed[j]:
                j += 1
            if j - i >= min_len:
                drift_segs.append((i, j))
                for k in range(i, j):
                    out[k] |= set(fixed[k]) | {"SHIFT"}
            i = j

        # 油门键自动识别：不同录像的键位可能不同（实测 36"13 的油门是 W，↑ 全程不亮）。
        # 判据：谁在整段里常亮（>=45%）谁就是油门；另一个才可能是小喷。
        def _duty(k: str) -> float:
            return sum(1 for fr in fixed if k in fr) / max(1, len(fixed))
        du, dw = _duty("UP"), _duty("W")
        if dw >= 0.45 and du < 0.20:
            throttle, boost = "W", None
        else:
            throttle, boost = "UP", "W"
        thr_note = {"throttle_key": throttle, "boost_key": boost,
                    "duty_up": round(du, 3), "duty_w": round(dw, 3)}

        rows = [json.loads(l) for l in (DEMOS / name / "demo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        # 帧与标签对齐：demo.jsonl 与视频逐帧一一对应（ingest 用 save_hz=60 全帧）
        m = min(len(rows), len(out))
        n_keys = 0
        flicker = 0
        prev = set()
        for i in range(m):
            s = out[i]
            act = {k: 0 for k in ACTIONS}
            act["accel"] = int(throttle in s)
            act["nitro"] = int(boost in s) if boost else 0
            act["drift"] = int("SHIFT" in s)
            act["left"] = int("LEFT" in s)
            act["right"] = int("RIGHT" in s)
            rows[i].update(act)
            n_keys += 1 if s else 0
            if i and (("LEFT" in s) != ("LEFT" in prev)):
                flicker += 1
            prev = s
        (DEMOS / name / "demo.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        duty = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in ACTIONS}
        info = {
            "frames": m, "used_keys": sorted(keep), "dropped_left_frames": dropped_left,
            "drift_segs": [(round(i / fps, 2), round(j / fps, 2), round((j - i) / fps * 1000)) for i, j in drift_segs],
            "left_flips": flicker, "no_key_ratio": round(1 - n_keys / max(1, m), 3),
            "duty": {k: v for k, v in duty.items() if v},
            **thr_note,
        }

        if a.validate:
            # 用相位相关测近端路面的横移 dx：向右转 -> 场景向左移 -> dx<0。
            # 比"掩码 bbox 中心"灵敏一个量级（后者在宽路上几乎不动）。
            files = sorted(glob.glob(str(DEMOS / name / "frames" / "*.jpg")))
            h, w = cv2.imread(files[0]).shape[:2]
            y0, y1 = int(h * 0.70), int(h * 0.98)
            x0, x1 = int(w * 0.14), int(w * 0.86)
            prev, dx, idx = None, [], []
            for i in range(0, min(len(files), m), a.stride):
                g = cv2.imread(files[i], cv2.IMREAD_GRAYSCALE)
                if g is None:
                    continue
                b = np.float32(g[y0:y1, x0:x1])
                if prev is not None:
                    (sx, _sy), _r = cv2.phaseCorrelate(prev, b)
                    dx.append(sx)
                    idx.append(i)
                prev = b
            dx = np.array(dx)
            right = np.array([rows[i]["right"] for i in idx], float)
            drift = np.array([rows[i]["drift"] for i in idx], float)
            corr = float(np.corrcoef(dx, right)[0, 1]) if dx.std() > 1e-6 else float("nan")
            corr_d = float(np.corrcoef(dx, drift)[0, 1]) if dx.std() > 1e-6 else float("nan")
            eff = float((dx[right > 0].mean() - dx[right == 0].mean()) / (dx.std() + 1e-9)) \
                if (right > 0).any() else float("nan")
            info["validate"] = {"samples": int(len(dx)), "corr_right_vs_dx": round(corr, 3),
                                "corr_drift_vs_dx": round(corr_d, 3),
                                "effect_size_right": round(eff, 2),
                                "expect": "corr 为负（右转 -> 画面左移）"}
            # 判定：方向正确 + 相关性显著（n>200 时 |corr|>0.10 即 p<0.01）
            good = (not np.isnan(corr)) and corr < -0.10
            info["label_quality"] = "可用" if good else "噪声过大"
        report[name] = info
        print(f"\n=== {name} ===")
        print(f"帧 {m}｜使用键 {sorted(keep)}｜丢弃左打 {dropped_left} 帧｜无键 {info['no_key_ratio']:.1%}")
        print(f"油门键={info['throttle_key']} 小喷键={info['boost_key']}｜占空比 {info['duty']}")
        print(f"漂移 {len(drift_segs)} 段: {info['drift_segs']}")
        if "validate" in info:
            v = info["validate"]
            print(f"验证 corr(RIGHT, dx) = {v['corr_right_vs_dx']}（{v['expect']}）｜"
                  f"效应量 {v['effect_size_right']}σ｜corr(drift,dx) {v['corr_drift_vs_dx']}｜"
                  f"判定 **{info['label_quality']}**")

    (ROOT / "data" / "panel_labels_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n报告 -> data/panel_labels_report.json")


if __name__ == "__main__":
    main()
