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

ACTIONS = ["accel", "nitro", "brake", "left", "right", "drift", "item"]
CACHE = Path(__file__).resolve().parents[2] / "data" / "cache"
DEMOS = Path(__file__).resolve().parents[2] / "data" / "demos"


@dataclass
class Sample:
    frames: list[Path]
    actions: np.ndarray          # (6,) float32
    src: str


# 多尺度时序偏移（单位：帧）
# ⚠️ 注意：这些偏移是「帧序号」，实际跨度取决于录制的真实帧率。
# 历史演示实测 15.87Hz（dt 中位 63ms），所以 -16 帧 = 1008ms，而不是注释里常写的 800ms。
# 推理侧若按 20Hz 抽帧（50ms/帧），-16 帧 = 800ms -> 与训练侧差 20%+。
# 见 docs/demo_timing_analysis.md；修好后应改为按毫秒定义偏移。
# 在 50ms/帧 下：0/50/100/200/300/450/600/800ms —— 既有即时反应，也有 45m 的前瞻
MULTI_OFFSETS = [0, -1, -2, -4, -6, -9, -12, -16]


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


def build_cache(demo: Path, size: tuple[int, int], rows: list[dict]) -> Path:
    """把整段演示预解码成 .npy（N,H,W,3 uint8），避免训练时反复解 JPEG。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    w, h = size
    out = CACHE / f"{demo.name}_{w}x{h}.npy"
    meta = CACHE / f"{demo.name}_{w}x{h}.json"
    if out.exists() and meta.exists():
        return out
    arr = np.zeros((len(rows), h, w, 3), dtype=np.uint8)
    for i, r in enumerate(rows):
        img = cv2.imread(str(r["path"]))
        if img is None:
            continue
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        arr[i] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    np.save(out, arr)
    meta.write_text(json.dumps({"frames": [r["f"] for r in rows],
                                "t": [r.get("t", 0.0) for r in rows],
                                "act": [[r.get(a, 0) for a in ACTIONS] for r in rows]},
                               ensure_ascii=False), encoding="utf-8")
    return out


class DemoDataset(Dataset):
    def __init__(self, window: int = 3, size: tuple[int, int] = (160, 90),
                 stride: int = 1, only_race: bool = True, demos: list[str] | None = None,
                 skip_start: float = 0.0, include_selfplay: bool = False,
                 offsets: list[int] | None = None) -> None:
        self.window = window
        self.offsets = offsets
        self.size = size
        self.samples: list[Sample] = []
        self.caches: dict = {}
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
            if sum(r.get(a, 0) for r in rows for a in ACTIONS) == 0:
                continue
            t_race0 = rows[0].get("t", 0.0)
            cache = None
            try:
                cache = np.load(build_cache(d, size, rows), mmap_mode="r")
                self.caches[d.name] = cache
            except Exception:  # noqa: BLE001
                cache = None
            need = window - 1
            if self.offsets:
                need = max(abs(o) for o in self.offsets)
            for i in range(need, len(rows), stride):
                if skip_start and rows[i].get("t", 0.0) - t_race0 < skip_start:
                    continue
                act = np.array([rows[i].get(a, 0) for a in ACTIONS], dtype=np.float32)
                idxs = [i + o if self.offsets else i - (window - 1 - k)
                        for k, o in enumerate(self.offsets or range(window))]
                self.samples.append(Sample([(d.name, j) for j in idxs], act, d.name))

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
        name, idx = s.frames[-1]
        cache = self.caches.get(name)
        if cache is not None:
            idxs = [j for (_, j) in s.frames]
            x = np.concatenate([cache[j] for j in idxs], axis=2)
        else:
            frames = [self._read(Path(p)) if isinstance(p, Path) else None for p in s.frames]
            x = np.concatenate(frames, axis=2)
        # 只拼通道，其余（HWC->CHW、归一化）全部留给 GPU，CPU 零多余拷贝
        x = torch.from_numpy(x)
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
# 注意：QQ飞车是"两套并存"——↑ 是油门，W 是小喷，小喷时 ↑ 不松开。
# 所以 accel 只映射 ↑，W 由"小喷规则"额外叠加，不能合并成一个动作。
ACTION_KEYS: dict[str, str] = {
    "accel": "UP",
    "nitro": "W",
    "brake": "DOWN",
    "left": "LEFT",
    "right": "RIGHT",
    "drift": "SHIFT",
    "item": "CTRL",
}
