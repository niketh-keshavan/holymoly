import numpy as np
import pytest

import holymoly

X = np.linspace(-60, 60, 241)


def lorentzian(center, width):
    return 1 / (1 + ((X - center) / width) ** 2)


def spectrum(seed):
    rng = np.random.default_rng(seed)
    y = 1000 + 0.5 * X
    y += -500 * lorentzian(-15, 2) + 100 * lorentzian(17, 3) + 80 * lorentzian(30, 2.5)
    return y + rng.normal(0, 12, X.size)


@pytest.mark.parametrize("seed", range(5))
def test_finds_the_features_strongest_first(seed):
    found = holymoly.find(X, spectrum(seed))
    assert found.troughs == pytest.approx([-15], abs=1)
    assert sorted(found.peaks) == pytest.approx([17, 30], abs=1)


def test_noise_alone_gives_almost_nothing():
    rng = np.random.default_rng(0)
    count = sum(
        len(np.concatenate(holymoly.find(X, rng.normal(100, 5, X.size)))) for _ in range(50)
    )
    assert count <= 1


def test_smooth_baseline_is_not_a_feature():
    rng = np.random.default_rng(1)
    y = 500 + 2 * X - 0.02 * X**2 + rng.normal(0, 5, X.size)
    assert len(np.concatenate(holymoly.find(X, y))) == 0


def test_broad_hole_in_a_narrow_scan():
    x = np.linspace(-35, 5, 81)
    y = 1750 - 950 / (1 + ((x + 15) / 4.5) ** 2) + np.random.default_rng(0).normal(0, 40, x.size)
    assert holymoly.find(x, y).troughs == pytest.approx([-15], abs=0.5)


def test_repeated_points_are_averaged():
    y = spectrum(0)
    for a, b in zip(holymoly.find(X, y), holymoly.find(np.r_[X, X], np.r_[y, y])):
        np.testing.assert_allclose(a, b, atol=1)


@pytest.mark.parametrize("seed", range(5))
def test_plateau_edges_are_not_features(seed):
    rng = np.random.default_rng(seed)
    step = np.arctan((X - 0) / 2) - np.arctan((X - 50) / 2)
    y = 1000 - 300 * step / np.pi + rng.normal(0, 12, X.size)
    assert len(np.concatenate(holymoly.find(X, y))) == 0


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("center", [0, -7])
def test_symmetric_brings_out_a_faint_pair(seed, center):
    y = 1000 - 500 * lorentzian(center, 2)
    y += 40 * (lorentzian(center - 21, 2.5) + lorentzian(center + 21, 2.5))
    y += np.random.default_rng(seed).normal(0, 14, X.size)
    found = holymoly.find(X, y, symmetric=True)
    assert found.troughs == pytest.approx([center], abs=0.5)
    assert sorted(found.peaks) == pytest.approx([center - 21, center + 21], abs=1)


@pytest.mark.parametrize("seed", range(10))
def test_symmetric_split_dips_without_a_central_hole(seed):
    y = 1000 - 200 * (lorentzian(-12, 2.5) + lorentzian(22, 2.5))
    y += np.random.default_rng(seed).normal(0, 14, X.size)
    found = holymoly.find(X, y, symmetric=True)
    assert sorted(found.troughs) == pytest.approx([-12, 22], abs=1)
    assert len(found.peaks) == 0


def test_symmetric_noise_alone_gives_almost_nothing():
    rng = np.random.default_rng(0)
    spectra = (rng.normal(100, 5, X.size) for _ in range(100))
    assert sum(len(np.concatenate(holymoly.find(X, y, symmetric=True))) > 0 for y in spectra) <= 3


@pytest.mark.parametrize("symmetric", [True, False])
def test_offsets_lists_each_pair_once(symmetric):
    y = 1000 - 500 * lorentzian(-5, 2)
    y += 100 * (lorentzian(-26, 2.5) + lorentzian(16, 2.5))
    y += -90 * (lorentzian(-45, 2.5) + lorentzian(35, 2.5))
    y += np.random.default_rng(0).normal(0, 8, X.size)
    assert holymoly.offsets(X, y, symmetric=symmetric) == pytest.approx([21, 40], abs=0.5)


def test_offsets_is_empty_without_a_hole_or_side_features():
    noise = np.random.default_rng(0).normal(100, 5, X.size)
    assert len(holymoly.offsets(X, noise)) == 0
    assert len(holymoly.offsets(X, noise - 50 * lorentzian(0, 2))) == 0


@pytest.mark.parametrize("seed", range(5))
def test_obvious_bump_of_any_shape_is_found(seed):
    y = 1000 + 400 * np.exp(-(((X - 20) / 9) ** 4))  # flat topped, far from Lorentzian
    y += 200 * np.exp(-(((X - 20) / 3) ** 2))
    y += np.random.default_rng(seed).normal(0, 12, X.size)
    assert holymoly.find(X, y).peaks == pytest.approx([20], abs=2)
    assert len(holymoly.find(X, y, any_shape=False).peaks) == 0


@pytest.mark.parametrize("seed", range(5))
def test_gap_in_the_scan_is_not_a_feature(seed):
    x = np.r_[np.arange(-20, -4.5, 0.5), np.arange(10, 35.5, 0.5)]
    y = 1000 + 15 * x - 500 / (1 + ((x + 12) / 2) ** 2) + 300 / (1 + ((x - 25) / 3) ** 2)
    y += np.random.default_rng(seed).normal(0, 8, x.size)
    found = holymoly.find(x, y)
    assert found.troughs == pytest.approx([-12], abs=1)
    assert found.peaks == pytest.approx([25], abs=1)


def test_order_of_samples_does_not_matter():
    y = spectrum(0)
    order = np.random.default_rng(2).permutation(X.size)
    for a, b in zip(holymoly.find(X, y), holymoly.find(X[order], y[order])):
        np.testing.assert_array_equal(a, b)


def test_units_do_not_matter():
    y = spectrum(0)
    for a, b in zip(holymoly.find(X, y), holymoly.find(X * 1e6, y * 1e-3)):
        np.testing.assert_allclose(b, a * 1e6, atol=0.05e6)


@pytest.mark.parametrize(
    "x, y",
    [
        (np.arange(5), np.arange(5)),
        (np.arange(20), np.arange(19)),
        (np.zeros(20), np.arange(20)),
        (np.arange(20), np.full(20, np.nan)),
    ],
)
def test_bad_input_raises(x, y):
    with pytest.raises(ValueError):
        holymoly.find(x, y)
