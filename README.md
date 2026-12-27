holymoly
========

Finds the peaks and dips in a spectrum, so you don't have to type fit guesses in
by hand.

    pip install holymoly

```python
import holymoly

peaks, troughs = holymoly.find(x, y)
```

Both are arrays of x positions, tallest first.

If you're fitting a central hole with side holes and antiholes, `offsets` gives
how far each side feature is from the hole. You can pass that in as `f_guess`.

```python
f_guess = holymoly.offsets(x, y)  # e.g. array([21.6, 43.5])
```

For a hole with an arbitrary number of side features on one side, `antiholes` returns
how far each sits from the hole, in increasing order, and its sign: +1 for a peak,
-1 for a dip. The hole is the largest deviation from the median in `hole_window`.

```python
found = holymoly.antiholes(x, y, hole_window=(-25, -5), antihole_window=(8, 40))
found.offsets  # e.g. array([29.5, 44.5])
found.signs  # array([-1, 1])
```

Options:

- `threshold` (default 5): lower it to pick up weaker features. You'll get more
  junk too.
- `symmetric`: averages the two sides of the spectrum, which helps with faint
  mirrored pairs. On by default in `offsets`, off in `find`.
- `any_shape`: also report anything that clearly sticks out, Lorentzian or not.
  On by default in `find`, off in `offsets`. When it's on you'll also get broad
  humps and other background structure.
- `count`: with `antiholes`, keep only the strongest that many.
- `hole_profile`: with `antiholes`, a second spectrum `(x, y)` to take the hole
  from, such as a binned or background-subtracted one.

x should be evenly spaced, apart from gaps between scan ranges. A feature cut off
by the end of a scan can be missed, and so can one of two features that sit close
together, so plot what you get before trusting it.
