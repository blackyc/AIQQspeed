"""采集守卫规则自检：用合成帧验证每条规则是否真的会触发。

    python -m tools.guard_selftest
"""
from __future__ import annotations

import numpy as np

from qqracing.vision.guard import CaptureGuard

W, H = 1280, 800


def normal() -> np.ndarray:
    """有纹理的假画面（渐变 + 噪点 + 方块），避免被判 flat。"""
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:H, 0:W]
    img = np.stack([(x * 255 // W), (y * 255 // H), ((x + y) * 127 // (W + H))], -1).astype(np.uint8)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 18, img.shape), 0, 255).astype(np.uint8)
    for i in range(0, W, 80):
        img[:, i:i + 6] = 220
    return img


def black() -> np.ndarray:
    return np.zeros((H, W, 3), np.uint8)


def flat() -> np.ndarray:
    return np.full((H, W, 3), 128, np.uint8)


def resized() -> np.ndarray:
    return np.full((720, 1280, 3), 90, np.uint8)


def run(name: str, frames: list[np.ndarray], expect: set[str], **kw) -> bool:
    g = CaptureGuard(expect_size=(W, H), check_env=False, **kw)
    reasons: set[str] = set()
    ok = True
    for f in frames:
        h = g.check(f)
        reasons |= set(h.reasons)
        ok = h.ok
    hit = expect <= reasons
    print(f"{'PASS' if hit else 'FAIL'}  {name:<22} 期望={sorted(expect)} 实际={sorted(reasons)}")
    return hit


def main() -> None:
    base = [normal() for _ in range(3)]
    results = [
        run("正常帧", base, set()),
        run("全黑帧", [normal(), black()], {"black_frame"}),
        run("纯色帧", [normal(), flat()], {"flat_frame"}),
        run("尺寸突变", [normal(), resized()], {"size_mismatch"}),
        run("静止(软规则)", [normal()] * 320, set()),
        run("静止(硬规则)", [normal()] * 320, {"frozen"}, frozen_hard=True),
        run("黑+尺寸双错", [black(), resized()], {"black_frame", "size_mismatch"}),
    ]
    print(f"\n{sum(results)}/{len(results)} 通过")


if __name__ == "__main__":
    main()
