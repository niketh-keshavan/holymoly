import numpy as np
import pytest

import holymoly

X = np.linspace(-60, 60, 241)


def lorentzian(center, width):
    return 1 / (1 + ((X - center) / width) ** 2)


def chasm(seed=0):
    y = 1000 - 500 * lorentzian(-15, 2)
    y += -100 * lorentzian(14.5, 2) + 200 * lorentzian(29.5, 2)
    return y + np.random.default_rng(seed).normal(0, 5, X.size)


def find(y, **kwargs):
    windows = {"hole_window": (-25, -5), "antihole_window": (8, 40), **kwargs}
    return holymoly.antiholes(X, y, **windows)


@pytest.mark.parametrize("seed", range(5))
def test_finds_offsets_and_signs(seed):
    found = find(chasm(seed))
    assert found.offsets == pytest.approx([29.5, 44.5], abs=0.5)
    assert found.signs == pytest.approx([-1, 1])


def test_leaves_out_the_hole():
    found = find(chasm(), antihole_window=(-20, 40))
    assert found.offsets == pytest.approx([29.5, 44.5], abs=0.5)


def test_keeps_the_strongest():
    found = find(chasm(), count=1)
    assert found.offsets == pytest.approx([44.5], abs=0.5)
    assert found.signs == pytest.approx([1])


def test_hole_profile_takes_the_hole_from_another_spectrum():
    noise = np.random.default_rng(0).normal(0, 3, X.size)
    spectrum = 1000 - 300 * lorentzian(-15, 2) - 700 * lorentzian(-22, 2)
    spectrum += 200 * lorentzian(30, 2) + noise
    profile = 1000 - 300 * lorentzian(-15, 2) + 200 * lorentzian(30, 2)
    found = holymoly.antiholes(
        X,
        spectrum,
        hole_window=(-25, -5),
        antihole_window=(8, 40),
        hole_profile=(X, profile),
    )
    assert found.offsets == pytest.approx([45], abs=0.5)


def test_empty_without_side_features():
    found = find(chasm(), antihole_window=(45, 55))
    assert len(found.offsets) == 0
    assert len(found.signs) == 0


def test_hole_window_without_samples_raises():
    with pytest.raises(ValueError):
        holymoly.antiholes(X, chasm(), hole_window=(80, 90), antihole_window=(8, 40))


def test_passes_the_threshold(monkeypatch):
    thresholds = []

    def find(x, y, *, threshold):
        thresholds.append(threshold)
        return np.array([]), np.array([])

    monkeypatch.setattr("holymoly.core.find", find)
    holymoly.antiholes(
        X, chasm(), hole_window=(-25, -5), antihole_window=(8, 40), threshold=8
    )
    assert thresholds == [8]
