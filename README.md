wheresmyhole
============

Finds peaks and dips in a spectrum, to use as starting guesses for a fit.

Made for spectral hole burning in solids, where picking out holes and antiholes
by hand for every scan gets old.

    pip install wheresmyhole

```python
import wheresmyhole

peaks, troughs = wheresmyhole.find(x, y)
```

You get back x positions, tallest first.

For hole burning fits that want each side feature as a distance from the hole:

```python
f_guess = wheresmyhole.offsets(x, y)  # mirrors the two sides by default
# e.g. array([21.6, 43.5])
```

- `symmetric=True` if features come in mirror pairs, like holes and antiholes.
  Helps with faint ones.
- `threshold=4` to pick up weaker features (default 5), along with more junk.

It looks for Lorentzian shapes and expects evenly spaced x. It will miss things
you can barely see, so plot the result the first time.
