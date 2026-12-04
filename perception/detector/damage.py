"""Makes a clean picture look like a bad camera. The size never changes: boxes stay valid."""

from __future__ import annotations

import zlib

import numpy as np

KINDS = ("blur", "noise", "dark", "low_res", "jpeg")


def damage(bgr: np.ndarray, name: str, kind: str | None = None) -> np.ndarray:
    """Damage a picture in one random way. The same `name` always gives the same damage."""
    import cv2

    rng = np.random.default_rng(zlib.crc32(name.encode()))
    kind = kind or KINDS[rng.integers(len(KINDS))]
    h, w = bgr.shape[:2]
    if kind == "blur":
        return cv2.GaussianBlur(bgr, (0, 0), rng.uniform(1.5, 3.5))
    if kind == "low_res":
        f = rng.uniform(0.25, 0.5)
        small = cv2.resize(bgr, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "jpeg":
        _, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(8, 30))])
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    light = rng.uniform(0.2, 0.5) if kind == "dark" else 1.0
    grain = rng.uniform(3, 8) if kind == "dark" else rng.uniform(12, 30)
    out = bgr.astype(np.float32) * light + rng.normal(0, grain, bgr.shape).astype(np.float32)
    return out.clip(0, 255).astype(np.uint8)
