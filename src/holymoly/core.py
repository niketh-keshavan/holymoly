from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks

WINDOW = 2.5  # half size of the fit window, in widths
SEPARATION = 2  # closest two reported features may be, in widths
REACH = 3  # extent of a feature's flanks, in widths
MAX_CHI2 = 2  # a fit this close to the noise is a Lorentzian
MAX_MISFIT = 0.2  # so is one whose scatter is this small compared with its height
STEP_RATIO = 0.6  # reject as an edge if a step leaves this fraction of the chi squared
STRONG = 5  # a bump this many times the noise is kept whatever its shape
SALIENT = 0.08  # if it also stands out by this fraction of the range of the data


class Found(NamedTuple):
    """x positions of Lorentzian features, each array ordered tallest first."""

    peaks: np.ndarray
    troughs: np.ndarray


class Antiholes(NamedTuple):
    """Offsets of side features from the central hole, increasing, and their signs."""

    offsets: np.ndarray
    signs: np.ndarray


def _noise(y):
    """Estimates white noise from second differences, which cancel smooth structure."""
    second = np.diff(y, 2)
    sigma = 1.4826 * np.median(np.abs(second - np.median(second))) / np.sqrt(6)
    return max(sigma, 1e-9 * (np.ptp(y) or 1.0))


def _unit(vectors, basis):
    """Removes the basis directions from each row and normalizes what is left."""
    for direction in basis:
        vectors = vectors - np.sum(vectors * direction, axis=-1, keepdims=True) * direction
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.where(norm > 1e-6, vectors / np.maximum(norm, 1e-6), 0), norm[..., 0]


class _Templates:
    """Every trial (center, width), each with a straight local baseline."""

    def __init__(self, x, widths):
        dx = np.median(np.diff(x))
        grid = np.arange(x[0] + dx, x[-1] - dx / 2, dx / 2)
        self.center = np.tile(grid, len(widths))
        self.width = np.repeat(widths, len(grid))
        u = (x - self.center[:, None]) / self.width[:, None]
        self.window = (np.abs(u) < WINDOW).astype(float)
        self.points = self.window.sum(axis=1)

        flat, _ = _unit(self.window, [])
        slope, _ = _unit(self.window * u, [flat])
        self.baseline = [flat, slope]
        self.lorentzian, self.norm = _unit(self.window / (1 + u**2), self.baseline)
        # A step somewhere near the center, to tell edges apart from peaks.
        self.steps = [
            _unit(self.window * (u > edge), self.baseline)[0] for edge in np.linspace(-1, 1, 5)
        ]

    def score(self, y, noise):
        """Returns the signed signal to noise ratio and the height of each template."""
        overlap = self.lorentzian @ y
        total = self.window @ y**2
        for direction in self.baseline:
            total = total - (direction @ y) ** 2
        scatter = (total - overlap**2) / np.maximum(self.points - 3, 1)
        snr = overlap / np.sqrt(np.maximum(scatter, noise**2))
        step = np.max([np.abs(s @ y) for s in self.steps], axis=0)
        usable = (self.points >= 6) & (self.norm > 0.3) & (np.abs(overlap) > step)
        return np.where(usable, snr, 0), overlap / np.maximum(self.norm, 0.3)


def _best_fit(x, y, shape, width, noise, max_width):
    """Fits `shape` plus a straight line, with its center near x = 0.

    Returns the fitted (center, width), height and residual.
    """

    def solve(p):
        columns = np.array([np.ones_like(x), x, shape((x - p[0]) / p[1])]).T
        coefficients = np.linalg.lstsq(columns, y, rcond=None)[0]
        return coefficients[2], y - columns @ coefficients

    low = np.array([-1.5 * width, width / 3])
    high = np.array([1.5 * width, 1.6 * max_width])
    best = min(
        (
            least_squares(
                lambda p: solve(p)[1] / noise,
                np.clip([start, width], low, high),
                bounds=(low, high),
                x_scale=width,
            )
            for start in (-width / 2, 0, width / 2)
        ),
        key=lambda result: result.cost,
    )
    return best.x, *solve(best.x)


def _lorentzian(u):
    return 1 / (1 + u**2)


def _segments(x):
    """Splits sorted x into the slices that have no gap in them."""
    gaps = np.flatnonzero(np.diff(x) > 3 * np.median(np.diff(x))) + 1
    return [slice(a, b) for a, b in zip(np.r_[0, gaps], np.r_[gaps, len(x)])]


def _prominent(x, y, noise, reach):
    """Finds the bumps and dips that are obvious by eye, whatever their shape.

    Yields (sign, position, prominence, width). Prominence is judged within `reach` of
    the extremum, so noise on a plateau does not inherit the height of the plateau.
    """
    dx = np.median(np.diff(x))
    segments = _segments(x)
    smooth = [gaussian_filter1d(y[part], 1, mode="nearest") for part in segments]
    floor = max(STRONG * noise, SALIENT * np.ptp(np.concatenate(smooth)))
    for part, values in zip(segments, smooth):
        for sign in (1, -1):
            window = 2 * int(reach / dx) + 1
            index, found = find_peaks(sign * values, prominence=floor, width=2, wlen=window)
            for i, prominence, width in zip(index, found["prominences"], found["widths"]):
                yield sign, x[part][i], prominence, width * dx


def _fit(x, y, center, width, sign, noise, max_width):
    """Fits a Lorentzian on a straight line near a candidate.

    Returns the fitted center and height, or None if the data there are not
    Lorentzian shaped.
    """
    x = x - center
    near = np.abs(x) < 2 * max_width
    (offset, fitted_width), height, residual = _best_fit(
        x[near], y[near], _lorentzian, width, noise, max_width
    )
    scatter = np.sqrt(np.sum(residual**2) / max(near.sum() - 5, 1))
    close = scatter**2 < MAX_CHI2 * noise**2 or scatter < MAX_MISFIT * abs(height)
    if not close or height * sign <= 0 or fitted_width > 1.2 * max_width:
        return None

    # The edge of a plateau can pass for a Lorentzian nearby, but not further out.
    wide = np.abs(x) < 3 * max_width
    peak, step = (
        np.sum(_best_fit(x[wide], y[wide], shape, width, noise, max_width)[2] ** 2)
        for shape in (_lorentzian, np.arctan)
    )
    if step < STEP_RATIO * peak:
        return None
    position = center + offset
    # A feature cut off by the end of the scan, or by a gap in it, cannot be told
    # from a baseline.
    part = next((x[s] for s in _segments(x) if x[s][0] <= offset <= x[s][-1]), None)
    if part is None or min(offset - part[0], part[-1] - offset) < fitted_width:
        return None
    return position, height


def _symmetrize(x, y):
    """Averages y with its mirror image about the x where the two sides agree best."""
    dx = np.median(np.diff(x))
    level = y - np.polyval(np.polyfit(x, y, 1), x)  # a slope is not mirrored
    quarter = (x[-1] - x[0]) / 4

    def agreement(center):
        d = np.arange(dx / 2, min(center - x[0], x[-1] - center), dx)
        right, left = (np.interp(center + side * d, x, level) for side in (1, -1))
        right, left = right - right.mean(), left - left.mean()
        scale = np.linalg.norm(right) * np.linalg.norm(left)
        return right @ left / scale if scale else 0

    center = max(np.arange(x[0] + quarter, x[-1] - quarter, dx / 2), key=agreement)
    mirrored = 2 * center - x
    both = (mirrored >= x[0]) & (mirrored <= x[-1])
    return np.where(both, (y + np.interp(mirrored, x, y)) / 2, y), center


def _add_mirrors(found, center, low, high, tolerance):
    """Gives every (position, height) its partner on the other side of `center`."""
    for position, size in list(found):
        partner = 2 * center - position
        if low <= partner <= high and all(abs(partner - p) > tolerance for p, _ in found):
            found.append((partner, size))


def find(x, y, *, symmetric=False, threshold=5.0, max_features=20, any_shape=True):
    """Finds the x positions of peaks and troughs in a 1D spectrum.

    Every position is compared with Lorentzians of several widths on a straight local
    baseline. Each match is then fitted, and kept only if the data there really are
    Lorentzian shaped. At most one is reported per neighbourhood, and the tallest come first. With
    `any_shape`, features that are obvious by eye are added after that test.

    Args:
        x: Sample positions, in any order, roughly evenly spaced.
        y: Signal at each position.
        symmetric: Set for spectra that mirror about some x, such as holes and
            antiholes around the burn frequency. The two sides are averaged before
            searching, which brings out faint pairs. The center is found from the data.
        threshold: Smallest matched height over its uncertainty to report.
        max_features: Upper limit on peaks and troughs together.
        any_shape: Also report bumps and dips that are obvious by eye without being
            Lorentzian. This includes broad background structure.

    Returns:
        A `Found` of two arrays, `peaks` and `troughs`.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 10:
        raise ValueError("x and y must be 1D arrays of the same length, at least 10.")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must be finite.")
    x, index = np.unique(x, return_inverse=True)  # sorted, repeated points averaged
    y = np.bincount(index, weights=y) / np.bincount(index)
    if len(x) < 10:
        raise ValueError("x must have at least 10 different values.")
    if symmetric:
        y, mirror = _symmetrize(x, y)

    dx = np.median(np.diff(x))
    span = x[-1] - x[0]
    # Wide enough in samples that narrow scans still allow broad features.
    widest = max(min(max(span / 24, 12 * dx), span / 6), 3 * dx)
    widths = np.geomspace(1.5 * dx, widest, 8)
    templates = _Templates(x, widths)
    noise = _noise(y)

    y = y - np.median(y)
    snr, height = templates.score(y, noise)
    free = np.abs(snr) >= threshold
    peaks, troughs = [], []
    while free.any() and len(peaks) + len(troughs) < max_features:
        best = int(np.argmax(np.where(free, np.abs(snr), 0)))
        center, width = templates.center[best], templates.width[best]
        distance = np.abs(templates.center - center)
        fitted = _fit(x, y, center, width, np.sign(snr[best]), noise, widths[-1])
        if fitted is None:
            free &= distance > width
            continue
        position, size = fitted
        if all(abs(position - other) > SEPARATION * width for other, _ in peaks + troughs):
            (peaks if snr[best] > 0 else troughs).append((position, abs(size)))
        free &= distance > SEPARATION * np.maximum(templates.width, width)
        # The flanks of a feature look like features too. Nearby candidates must
        # still be there once it is subtracted.
        without, _ = templates.score(y - height[best] / (1 + ((x - center) / width) ** 2), noise)
        touches = distance < REACH * width + WINDOW * templates.width
        free &= ~touches | ((np.abs(without) >= threshold) & (without * snr > 0))

    reach = 2 * widths[-1]
    obvious = _prominent(x, y, noise, reach) if any_shape else []
    for sign, position, size, width in sorted(obvious, key=lambda feature: -feature[2]):
        if len(peaks) + len(troughs) >= max_features:
            break
        # The dip between two peaks stands out too, and the other way around.
        flanks = [p for p, _ in (troughs if sign > 0 else peaks) if abs(p - position) < reach]
        if flanks and min(flanks) < position < max(flanks):
            continue
        if all(abs(position - other) > max(width / 2, 4 * dx) for other, _ in peaks + troughs):
            (peaks if sign > 0 else troughs).append((position, size))

    if symmetric:
        for found in (peaks, troughs):
            _add_mirrors(found, mirror, x[0], x[-1], 3 * dx)

    return Found(
        *(np.array([p for p, _ in sorted(f, key=lambda f: -f[1])]) for f in (peaks, troughs))
    )


def offsets(x, y, *, symmetric=True, threshold=5.0, any_shape=False):
    """Finds how far the side features are from the central hole.

    The hole is taken to be the tallest trough. A pair of features the same distance
    to either side of it is listed once. The result can be passed as `f_guess` to a
    fit of a hole with mirrored side holes and antiholes.

    Args:
        x: Sample positions, in any order, roughly evenly spaced.
        y: Signal at each position.
        symmetric: Average the two sides of the spectrum first, as in `find`.
        threshold: As in `find`.
        any_shape: As in `find`, but off by default because a fit is better served by
            Lorentzian features only.

    Returns:
        The distances in increasing order, in the units of x. Empty if no hole or no
        side features are found.
    """
    peaks, troughs = find(x, y, symmetric=symmetric, threshold=threshold, any_shape=any_shape)
    if not len(troughs):
        return np.array([])
    distances = np.sort(np.abs(np.r_[peaks, troughs[1:]] - troughs[0]))
    if not len(distances):
        return distances
    # The two members of a pair differ slightly, so average values that nearly agree.
    tolerance = 3 * np.median(np.diff(np.unique(x)))
    groups = np.split(distances, np.flatnonzero(np.diff(distances) > tolerance) + 1)
    return np.array([group.mean() for group in groups])


def antiholes(
    x,
    y,
    *,
    hole_window,
    antihole_window,
    hole_profile=None,
    count=None,
    threshold=5.0,
    separation=2.0,
):
    """Finds the side features around a central hole, as offsets from it and signs.

    The hole is the point in `hole_window` furthest from the median there. Side
    features are the peaks and troughs that `find` reports in `antihole_window`
    and further than `separation` from the hole. A peak has sign +1, a trough -1.

    Args:
        x: Sample positions, in any order, roughly evenly spaced.
        y: Signal at each position.
        hole_window: (low, high) around the central hole.
        antihole_window: (low, high) holding the side features.
        hole_profile: (x, y) of a second spectrum to take the hole from, such as
            a binned or background-subtracted one. Defaults to the searched spectrum.
        count: Keep only the strongest this many. None keeps all that are found.
        threshold: As in `find`.
        separation: Side features closer than this to the hole are left out.

    Returns:
        An `Antiholes` of offsets in increasing order and their signs, empty if no
        side feature is found.
    """
    px, py = (x, y) if hole_profile is None else hole_profile
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    in_hole = (px >= hole_window[0]) & (px <= hole_window[1])
    if not in_hole.any():
        raise ValueError("hole_window has no samples.")
    hole = py[in_hole]
    f0 = px[in_hole][np.argmax(np.abs(hole - np.median(hole)))]

    peaks, troughs = find(x, y, threshold=threshold)
    found = [(f, 1) for f in peaks] + [(f, -1) for f in troughs]
    found = [
        (f, sign)
        for f, sign in found
        if antihole_window[0] <= f <= antihole_window[1] and abs(f - f0) > separation
    ]
    if count is not None and len(found) > count:
        xs = np.asarray(x, dtype=float)
        ys = np.asarray(y, dtype=float)
        order = np.argsort(xs)
        median = np.median(ys[(xs >= antihole_window[0]) & (xs <= antihole_window[1])])
        found.sort(key=lambda item: -abs(np.interp(item[0], xs[order], ys[order]) - median))
        found = found[:count]
    found.sort()
    return Antiholes(
        np.array([f - f0 for f, _ in found]), np.array([sign for _, sign in found])
    )
