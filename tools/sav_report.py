"""汇总六个 sav 的解析结果并画轨迹 SVG（纯 Python，无 matplotlib）。

用法：python tools/sav_report.py
输出：data/reports/sav_summary.json, data/reports/track_putong.svg
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data" / "reports"
NAMES = ["putong", "cheshen", "putong_high", "putong_low", "cheshen_high", "cheshen_low"]


def load_frames(name):
    p = ROOT / f"frames_{name}.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def draw_svg(rows, out_path):
    xs = [r["x"] for r in rows]
    ys = [r["y"] for r in rows]
    w, h, pad = 900, 700, 40
    x0, x1 = min(xs) - 20, max(xs) + 20
    y0, y1 = min(ys) - 20, max(ys) + 20
    sx = (w - 2 * pad) / (x1 - x0)
    sy = (h - 2 * pad) / (y1 - y0)
    s = min(sx, sy)

    def pt(x, y):
        return pad + (x - x0) * s, h - pad - (y - y0) * s

    step = max(1, len(rows) // 4000)
    path = []
    for i in range(0, len(rows), step):
        px, py = pt(rows[i]["x"], rows[i]["y"])
        path.append(("M" if not path else "L") + f"{px:.1f},{py:.1f}")
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#101418"/>',
        f'<path d="{" ".join(path)}" fill="none" stroke="#3ad1ff" stroke-width="1.2"/>',
    ]
    for frac, col, label in ((0.0, "#7dff7a", "start"), (1.0, "#ff7a7a", "end")):
        r = rows[0] if frac == 0 else rows[-1]
        px, py = pt(r["x"], r["y"])
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{col}"/>')
        parts.append(f'<text x="{px + 8:.1f}" y="{py - 8:.1f}" fill="{col}" font-size="14">{label}</text>')
    parts.append(
        f'<text x="14" y="22" fill="#9aa" font-size="13">frames={len(rows)} '
        f'dur={(rows[-1]["ts"] - rows[0]["ts"]) / 1000:.1f}s</text>'
    )
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main():
    summary = {}
    for name in NAMES:
        meta = json.loads((ROOT / f"sav_{name}.json").read_text(encoding="utf-8"))
        rows = load_frames(name)
        sp = [
            math.hypot(r["vx"], r["vy"])
            for r in rows
            if r["vx"] is not None and r["vy"] is not None
        ]
        summary[name] = {
            "frames": len(rows),
            "duration_s": meta["duration_s"],
            "path_length": meta["path_length"],
            "layout": meta["layout"],
            "avg_speed": round(sum(sp) / len(sp), 3) if sp else None,
            "max_speed": round(max(sp), 3) if sp else None,
            "first_xy": [round(rows[0]["x"], 2), round(rows[0]["y"], 2)],
            "last_xy": [round(rows[-1]["x"], 2), round(rows[-1]["y"], 2)],
            "bbox": meta["bbox"],
        }
    (ROOT / "sav_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    draw_svg(load_frames("putong"), ROOT / "track_putong.svg")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
