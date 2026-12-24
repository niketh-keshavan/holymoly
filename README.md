wheresmyhole
============

Finds where the peaks and dips are in a spectrum, so you can hand them to a fit
as starting guesses.

This came out of spectral hole burning on rare-earth ions in crystals. You burn a
hole in an inhomogeneously broadened absorption line, scan across it, and fit the
hole, the antiholes and (with an electric field on) the Stark-split holes. The
fits need to know roughly where to look, and reading that off a plot by hand for
every run gets old.

It isn't specific to hole burning. Anything with roughly Lorentzian features on a
smooth background should work.

Installation
------------

    pip install git+https://github.com/niketh-keshavan/wheresmyhole

Needs Python 3.10+, numpy and scipy.

Usage
-----

```python
import numpy as np
import wheresmyhole

# a fake scan: a hole at -15 MHz and an antihole at +30 MHz
x = np.linspace(-60, 60, 241)
y = 1000 - 500 / (1 + ((x + 15) / 2) ** 2) + 90 / (1 + ((x - 30) / 2.5) ** 2)
y += np.random.default_rng(0).normal(0, 12, x.size)

peaks, troughs = wheresmyhole.find(x, y)
print(peaks)    # close to [30]
print(troughs)  # close to [-15]
```

Both arrays are ordered tallest first. You don't pass in widths, a noise level or
a baseline.

Holes and antiholes usually come in mirror pairs around the burn frequency. If
yours do, this helps with the faint ones:

```python
peaks, troughs = wheresmyhole.find(x, y, symmetric=True)
```

It averages the two sides before searching. The center is worked out from the
data, but has to be in the middle half of the scan. Don't use it if the two sides
look different.

`threshold` (default 5) is how far above the noise a feature has to be. Lower it
to pick up weaker ones, along with more junk.

What it won't do
----------------

- Find features you can barely see by eye. A fit on those would probably fail
  anyway.
- Separate two features that sit almost on top of each other.
- Report broad bumps, step edges, or anything cut off at the end of the scan.
  This is on purpose.
- Cope with unevenly spaced x.

The cutoffs were picked by trying it on one lab's hole-burning scans, so plot the
result the first time you use it on your own data.

Development
-----------

    git clone https://github.com/niketh-keshavan/wheresmyhole
    cd wheresmyhole
    uv run pytest
