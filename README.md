# wheresmyhole

Finds the x positions of Lorentzian peaks and troughs in a 1D spectrum, to use as
starting guesses for a fit. It takes only the data. A position is reported only if a
Lorentzian fit there matches the data.

```python
import wheresmyhole

peaks, troughs = wheresmyhole.find(x, y)  # two arrays of x values, tallest first
```

For a hole-burn scan, where the hole is the tallest trough and antiholes are peaks:

```python
counts = np.sum(data["counts_post"], axis=1) + np.sum(data["counts_post_dark"], axis=1)
found = wheresmyhole.find(frequencies_MHz, counts)
hole = found.troughs[0]
deltas = [p - hole for p in found.peaks if low <= p <= high][:2]
scan = HoleBurnScan(data, add_bright_counts=True)  # same counts as above
scan.fit_hole_n_antihole_spectrum(hole_window, (low, high), delta_guess=deltas)
```

## Mirrored spectra

```python
peaks, troughs = wheresmyhole.find(x, y, symmetric=True)
```

Holes and antiholes, and Stark-split holes, mirror about one frequency. With
`symmetric=True` the two sides are averaged first, which brings out faint pairs,
and features are reported in pairs. The center is found from the data, and must lie
in the middle half of the x range. Leave it off
if the two sides differ, for example with a chasm on one side.

## Threshold

`threshold` (default 5) is the smallest matched height over its uncertainty that
is reported. Lower it to catch faint features, at the cost of false ones. Check the
positions against a plot of the data before relying on them.

## What is rejected

- Shapes that a Lorentzian on a straight line does not fit.
- Steps, such as the edges of a plateau.
- Features too broad (half width over about 1/24 of the x range or 12 samples,
  whichever is larger), or cut off by the end of the data.

## Limits

- x must be roughly evenly spaced. Repeated x values are averaged.
- Faint features can be missed.
- Two features closer than twice the larger width are reported as one.
- The rejection limits were chosen on a handful of hole-burn scans.
