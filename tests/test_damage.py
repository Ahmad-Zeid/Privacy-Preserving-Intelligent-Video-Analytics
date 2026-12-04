"""Picture damage for training on bad cameras."""

import numpy as np
import pytest

pytest.importorskip("cv2")  # not installed in CI

from perception.detector.damage import KINDS, damage  # noqa: E402


@pytest.mark.parametrize("kind", KINDS)
def test_damage_keeps_the_size_and_is_repeatable(kind):
    img = np.random.default_rng(0).integers(0, 255, (72, 128, 3), np.uint8)
    out = damage(img, "a.jpg", kind)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert (out != img).any()
    assert (out == damage(img, "a.jpg", kind)).all()
