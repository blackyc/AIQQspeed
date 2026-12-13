"""把内置录像（MKV）解码成同步数据集：逐帧 速度 + 按键。

输入：录像视频（60fps，1280x800）+ 已提取的 keys.jsonl（同一条时间轴）
输出：data/demos/<name>/sync.jsonl   {t, spd, keys:[...]}
      data/demos/<name>/frames/      可选，抽帧存图（--frames 每 N 帧存一张）

用法：
  python -m tools.ref_from_mkv --video "..." --keys data/demos/kb_xxx/keys.jsonl \
      --name ref_30s970 --frames-every 0
"""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--keys", required=True, help="keys.jsonl（{t, keys}）")
    ap.add_argument("--name", required=True)
    ap.add_argument("--frames-every", type=int, default=0, help="每 N 帧存一张图，0=不存")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    from qqracing.vision.speed_ocr import load_templates, read_speed

    tpl = load_templates()
    keys = [json.loads(l) for l in Path(a.keys).read_text(encoding="utf-8").splitlines() if l.strip()]
    kt = [k["t"] for k in keys]

    out = ROOT / "data" / "demos" / a.name
    out.mkdir(parents=True, exist_ok=True)
    if a.frames_every:
        (out / "frames").mkdir(exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    rows = []
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = i / fps
        spd = read_speed(fr, tpl).value
        j = bisect.bisect_right(kt, t) - 1
        cur = keys[j]["keys"] if j >= 0 else []
        rows.append({"t": round(t, 4), "spd": spd, "keys": cur})
        if a.frames_every and i % a.frames_every == 0:
            cv2.imwrite(str(out / "frames" / f"{i:05d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        i += 1
        if a.max_frames and i >= a.max_frames:
            break
    cap.release()

    out.joinpath("sync.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # ---- 摘要：起步 / 弯道 / 漂移窗口 ----
    sp = [r["spd"] for r in rows]
    valid = [v for v in sp if v is not None]
    print(f"{a.name}: {len(rows)} 帧 {rows[-1]['t']:.1f}s | 速度 {min(valid)}~{max(valid)} 均值 {sum(valid)/len(valid):.0f}")

    drift = [r["t"] for r in rows if "DRIFT_Q" in r["keys"] or "SHIFT" in r["keys"]]
    w = [r["t"] for r in rows if "ACCEL_W" in r["keys"]]
    nitro = [r["t"] for r in rows if "NITRO_E" in r["keys"]]

    def windows(ts: list[float], gap: float = 0.3) -> list[tuple[float, float]]:
        if not ts:
            return []
        out_w, s, p = [], ts[0], ts[0]
        for t in ts[1:]:
            if t - p > gap:
                out_w.append((round(s, 2), round(p, 2)))
                s = t
            p = t
        out_w.append((round(s, 2), round(p, 2)))
        return out_w

    print(f"漂移 {len(drift)} 帧，窗口 {windows(drift)}")
    print(f"小喷W {len(w)} 帧，窗口 {windows(w)}")
    print(f"氮气E {len(nitro)} 帧，窗口 {windows(nitro)}")

    # 速度剖面：每 1s 采样，便于看跑法
    prof = []
    nxt = 0.0
    for r in rows:
        if r["t"] >= nxt:
            prof.append((round(r["t"], 1), r["spd"]))
            nxt += 1.0
    print("\n速度剖面(每秒):")
    print(" ".join(f"{t}:{v}" for t, v in prof))
    (out / "profile.json").write_text(json.dumps({"profile": prof,
                                                  "drift": windows(drift),
                                                  "w": windows(w),
                                                  "nitro": windows(nitro)}, ensure_ascii=False, indent=2),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
