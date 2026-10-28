import sys
import types

import numpy as np
import pytest

pytest.importorskip('numba')
from skimage.filters import gaussian


@pytest.mark.parametrize('severity', range(1, 11))
def test_glass_equivalence(monkeypatch, severity):
    from scripts.consistency.pipeline import configure_corruptions

    wrapper = types.SimpleNamespace(gaussian=gaussian)
    monkeypatch.setitem(sys.modules, 'libero.libero.envs', types.SimpleNamespace(env_wrapper=wrapper))
    configure_corruptions()
    image = np.random.default_rng(123).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    sigma, delta, iterations = [
        (.5, 1, 3), (.7, 1, 3), (.9, 2, 3), (1., 2, 2), (1.1, 3, 2),
        (1.3, 3, 2), (1.5, 4, 2), (1.8, 4, 2), (2.2, 5, 1), (2.5, 5, 1),
    ][severity - 1]
    np.random.seed(42)
    expected = np.uint8(gaussian(image / 255., sigma=sigma, channel_axis=-1) * 255)
    for _ in range(iterations):
        for h in range(image.shape[0] - delta, delta, -1):
            for w in range(image.shape[1] - delta, delta, -1):
                dx, dy = np.random.randint(-delta, delta, size=2)
                expected[h, w], expected[h + dy, w + dx] = expected[h + dy, w + dx], expected[h, w]
    expected = np.clip(gaussian(expected / 255., sigma=sigma, channel_axis=-1), 0, 1) * 255
    state = np.random.get_state()
    np.random.seed(42)
    actual = wrapper.glass_blur(image, severity)
    np.testing.assert_array_equal(actual, expected)
    for a, b in zip(np.random.get_state(), state):
        np.testing.assert_equal(a, b)
