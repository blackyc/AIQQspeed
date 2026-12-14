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
    actions: np.ndarray          # (7,) float32
    src: str
    feat: np.ndarray | None = None   # 本体感觉：过去3帧动作(21)+速度(1)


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
    all_rows = []
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p = demo / "frames" / r["f"]
        if not p.exists():
            continue
        r["path"] = p
        all_rows.append(r)
    if not only_race:
        return all_rows

    # 比赛帧索引缓存：避免每次（以及每个 DataLoader worker）都跑一遍 detect
    idx_file = demo / "race_index.json"
    if idx_file.exists():
        try:
            idx = set(json.loads(idx_file.read_text(encoding="utf-8")))
            return [r for i, r in enumerate(all_rows) if i in idx]
        except Exception:  # noqa: BLE001
            pass
    keep = []
    for i, r in enumerate(all_rows):
        if "rs" in r:                       # 录制/自跑自带判别分
            if r["rs"] > 0.8:
                keep.append(i)
            continue
        img = cv2.imread(str(r["path"]))
        if img is None or detect(img).name != "race":
            continue
        keep.append(i)
    try:
        idx_file.write_text(json.dumps(keep), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return [all_rows[i] for i in keep]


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
                 dirs: list[Path] | None = None,
                 offsets: list[int] | None = None, use_mask: bool = False,
                 grip_only: bool = False, use_state: bool = False) -> None:
        self.window = window
        self.offsets = offsets
        self.use_mask = use_mask
        self.grip_only = grip_only
        self.use_state = use_state
        self.state_caches: dict = {}
        self.size = size
        self.samples: list[Sample] = []
        self.caches: dict = {}
        self.mask_caches: dict = {}
        if dirs is None:
            # 任何含 demo.jsonl 的子目录都算数据集（曾写死 glob("demo*")，
            # 导致 ref_3097 这类回放灌入的数据被静默忽略 -> n=0）
            dirs = [d for d in sorted(DEMOS.iterdir()) if d.is_dir() and (d / "demo.jsonl").exists()]
        if not include_selfplay:
            # 自跑数据是模型的旧动作，混进来会把"只踩油门"这种坏习惯放大
            dirs = [d for d in dirs if not d.name.startswith(("demo_sp_", "demo_vis_"))]
        if demos:
            dirs = [d for d in dirs if d.name in demos]
        for d in dirs:
            rows = load_demo(d, only_race)
            if len(rows) <= window:
                continue
            if self.use_mask:
                mp = CACHE / f"{d.name}_mask_{size[0]}x{size[1]}.npy"
                if not mp.exists():
                    print(f"[跳过] {d.name} 缺掩码缓存")
                    continue
            # 全零 = 按键没采到（UIPI），这种录制直接丢弃，否则模型学到"永远不动"
            if sum(r.get(a, 0) for r in rows for a in ACTIONS) == 0:
                continue
            t_race0 = rows[0].get("t", 0.0)
            cache = None
            try:
                cache = np.load(build_cache(d, size, rows), mmap_mode="r")
                self.caches[d.name] = cache
                mpath = CACHE / f"{d.name}_mask_{size[0]}x{size[1]}.npy"
                if self.use_mask and mpath.exists():
                    mk = np.load(mpath, mmap_mode="r")
                    if len(mk) == len(rows):
                        self.mask_caches[d.name] = mk
                sp = CACHE / f"{d.name}_state_{size[0]}x{size[1]}.npy"
                if self.use_state and sp.exists():
                    st_arr = np.load(sp)
                    if len(st_arr) == len(rows):
                        self.state_caches[d.name] = st_arr
            except Exception:  # noqa: BLE001
                cache = None
            # 速度标量：相邻帧灰度差（20Hz 下的画面变化率），当作"我有多快"的代理
            speed = None
            sp_file = CACHE / f"{d.name}_speed_{size[0]}x{size[1]}.npy"
            if cache is not None and len(cache) > 1:
                try:
                    if sp_file.exists():
                        speed = np.load(sp_file)
                    else:
                        g = np.asarray(cache[..., 0], dtype=np.int16)
                        d1 = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))
                        speed = (np.concatenate([[d1[0]], d1]).astype(np.float32) / 20.0)
                        np.save(sp_file, speed)
                except Exception:  # noqa: BLE001
                    speed = None
            need = window - 1
            if self.offsets:
                need = max(abs(o) for o in self.offsets)
            for i in range(need, len(rows), stride):
                if skip_start and rows[i].get("t", 0.0) - t_race0 < skip_start:
                    continue
                act = np.array([rows[i].get(a, 0) for a in ACTIONS], dtype=np.float32)
                if grip_only:
                    for k in ("drift", "nitro", "item"):
                        if k in ACTIONS:
                            act[ACTIONS.index(k)] = 0.0
                # 本体感觉特征：过去 3 帧动作（21 维）+ 速度标量（1 维）
                hist = []
                for k in (3, 2, 1):
                    j = max(0, i - k)
                    hist.extend(rows[j].get(a, 0) for a in ACTIONS)
                spd = float(np.sign(speed[i])) * min(1.0, speed[i]) if speed is not None else 0.0
                if self.use_state:
                    stc = self.state_caches.get(d.name)
                    feat = (np.asarray(stc[i], np.float32) if stc is not None and i < len(stc)
                            else np.zeros(4, np.float32))
                else:
                    feat = np.array(hist + [spd], dtype=np.float32)
                idxs = [i + o if self.offsets else i - (window - 1 - k)
                        for k, o in enumerate(self.offsets or range(window))]
                self.samples.append(Sample([(d.name, j) for j in idxs], act, d.name, feat))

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
            mk = self.mask_caches.get(name)
            if mk is not None:
                # 一次性预分配，避免 8 次中间拷贝：每帧 RGB(3)+掩码(1)
                per = 4
                x = np.empty((cache.shape[1], cache.shape[2], per * len(idxs)), np.uint8)
                for k, j in enumerate(idxs):
                    x[:, :, k * per:k * per + 3] = cache[j]
                    x[:, :, k * per + 3] = mk[j] * 255
            else:
                x = np.concatenate([cache[j] for j in idxs], axis=2)
        else:
            frames = [self._read(Path(p)) if isinstance(p, Path) else None for p in s.frames]
            x = np.concatenate(frames, axis=2)
        # 只拼通道，其余（HWC->CHW、归一化）全部留给 GPU，CPU 零多余拷贝
        x = torch.from_numpy(x)
        f = s.feat if s.feat is not None else np.zeros(1 + 3 * len(ACTIONS), np.float32)
        return x, torch.from_numpy(s.actions), torch.from_numpy(np.asarray(f, np.float32))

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
