"""给演示数据补速度标签（纯视觉读 HUD 数字，不需要游戏/内存）。

产出与原文件并存，不覆盖：
    data/demos/<demo>/demo_spd.jsonl   每行多一个 "spd" 字段（km/h，读失败为 null）

用法：
    python -m tools.speed_label                      # 全部 demo
    python -m tools.speed_label --demos demo5_021640
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from qqracing.vision.speed_ocr import load_templates, read_speed

ROOT = Path(__file__).resolve().parent.parent
DEMOS = ROOT / "data" / "demos"


def label_demo(demo: Path, tpl) -> dict:
    rows = [json.loads(l) for l in (demo / "demo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    vals: list[int | None] = []
    for r in rows:
        p = demo / "frames" / r["f"]
        img = cv2.imread(str(p)) if p.exists() else None
        spd = None
        if img is not None:
            spd = read_speed(img, tpl).value
        vals.append(spd)
        out.append({**r, "spd": spd})
    (demo / "demo_spd.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")

    race = [r for r in rows if "rs" in r and float(r.get("rs") or 0) >= 0.9]
    rv = [v for r, v in zip(rows, vals) if r in race and v is not None]
    stats = {
        "demo": demo.name,
        "frames": len(rows),
        "race_frames": len(race),
        "read_ok": int(sum(v is not None for v in vals)),
        "read_fail": int(sum(v is None for v in vals)),
        "race_min": int(min(rv)) if rv else None,
        "race_max": int(max(rv)) if rv else None,
        "race_mean": round(float(np.mean(rv)), 1) if rv else None,
    }
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", nargs="*", default=None)
    ap.add_argument("--out", default="data/reports/speed_labels.json")
    a = ap.parse_args()
    tpl = load_templates()
    names = a.demos or [d.name for d in sorted(DEMOS.iterdir()) if (d / "demo.jsonl").exists()]
    rows = []
    for n in names:
        d = DEMOS / n
        if not (d / "demo.jsonl").exists():
            continue
        s = label_demo(d, tpl)
        rows.append(s)
        print(f"{s['demo']}: 帧 {s['frames']} 读出 {s['read_ok']} 失败 {s['read_fail']} "
              f"比赛段速度 {s['race_min']}~{s['race_max']} (均值 {s['race_mean']})")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n统计写入 {out}")


if __name__ == "__main__":
    main()
