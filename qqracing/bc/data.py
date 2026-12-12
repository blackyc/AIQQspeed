"""行为克隆数据集：把人工演示拆成 (连续 N 帧, 动作向量) 样本。

    ds = DemoDataset(window=3, size=(160, 90))
    ds.summary()

只保留「比赛」阶段的帧（用 vision.ui 判别），其余阶段直接丢弃。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ACTIONS = ["accel", "brake", "left", "right", "drift", "item"]
DEMOS = Path(__file__).resolve().parents[2] / "data" / "demos"


@dataclass
class Sample:
    frames: list[Path]
    actions: np.ndarray          # (6,) float32
    src: str


def load_demo(demo: Path, only_race: bool = True) -> list[dict]:
    """读一次录制的 jsonl，可选只留比赛帧。"""
    from ..vision.ui import detect

    log = demo / "demo.jsonl"
    if not log.exists():
        return []
    rows = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p = demo / "frames" / r["f"]
        if not p.exists():
            continue
        if only_race:
            img = cv2.imread(str(p))
            if img is None or detect(img).name != "race":
                continue
        r["path"] = p
        rows.append(r)
    return rows


class DemoDataset(Dataset):
    def __init__(self, window: int = 3, size: tuple[int, int] = (160, 90),
                 stride: int = 1, only_race: bool = True, demos: list[str] | None = None,
                 skip_start: float = 0.0, include_selfplay: bool = False) -> None:
        self.window = window
        self.size = size
        self.samples: list[Sample] = []
        dirs = [d for d in sorted(DEMOS.glob("demo*")) if d.is_dir()]
        if not include_selfplay:
            # 自跑数据是模型的旧动作，混进来会把"只踩油门"这种坏习惯放大
            dirs = [d for d in dirs if not d.name.startswith("demo_sp_")]
        if demos:
            dirs = [d for d in dirs if d.name in demos]
        for d in dirs:
            rows = load_demo(d, only_race)
            if len(rows) <= window:
                continue
            # 全零 = 按键没采到（UIPI），这种录制直接丢弃，否则模型学到"永远不动"
            if sum(r[a] for r in rows for a in ACTIONS) == 0:
                continue
            t_race0 = rows[0].get("t", 0.0)
            for i in range(window - 1, len(rows), stride):
                if skip_start and rows[i].get("t", 0.0) - t_race0 < skip_start:
                    continue
                win = rows[i - window + 1: i + 1]
                act = np.array([win[-1][a] for a in ACTIONS], dtype=np.float32)
                self.samples.append(Sample([w["path"] for w in win], act, d.name))

    def __len__(self) -> int:
        return len(self.samples)

    def _read(self, p: Path) -> np.ndarray:
        img = cv2.imread(str(p))
        if img is None:
            return np.zeros((self.size[1], self.size[0], 3), np.uint8)
        img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.samples[i]
        frames = [self._read(p) for p in s.frames]
        x = np.concatenate(frames, axis=2)                     # H,W,3*N
        x = torch.from_numpy(x).permute(2, 0, 1).float() / 255.0
        return x, torch.from_numpy(s.actions)

    def summary(self) -> dict:
        if not self.samples:
            return {"n": 0}
        acts = np.stack([s.actions for s in self.samples])
        return {
            "n": len(self.samples),
            "window": self.window,
            "size": self.size,
            "duty": {a: round(float(acts[:, i].mean()), 3) for i, a in enumerate(ACTIONS)},
            "sources": sorted({s.src for s in self.samples}),
        }


if __name__ == "__main__":
    ds = DemoDataset()
    print(json.dumps(ds.summary(), ensure_ascii=False, indent=2))
    if len(ds):
        x, y = ds[0]
        print("x", tuple(x.shape), "y", y.tolist())


# 动作 -> 实际按键名（bridge 的 SCAN 表只认这些）
ACTION_KEYS: dict[str, str] = {
    "accel": "UP",
    "brake": "DOWN",
    "left": "LEFT",
    "right": "RIGHT",
    "drift": "SHIFT",
    "item": "CTRL",
}
