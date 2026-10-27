# AGENTS.md

## What this repository is

`eidos`, a standalone Python package that measures the shape of a time series
and names the model class it needs. The upstream Melting Pot contribution is
preserved under `meltingpot-patch/`.

The theme: do not assume a model class from a label. Measure invariants of the
data and let them choose. "The shape tells you the model class. You don't guess.
You compute. Then you build."

## Environment

* Python 3.13, `numpy`, `scipy`, `sklearn`, `absl-py`. No CUDA, no GPU.
* `dmlab2d` must be installed for the substrate integration test
  (`rollout_test.py`). It ships as a `cp313` wheel.
* Run tests with `pytest -q`. The suite is 81 tests and takes under a minute.
* The package is `eidos/`; tests are `tests/`. Imports are `from eidos import ...`.
* The Melting Pot integration test skips itself when `meltingpot` is absent.
* Keep everything under ~1.5 GB RAM. The heaviest step is the Betti filtration;
  it is capped by `max_points=100` and `n_steps=16`.

## Conventions (match upstream Melting Pot)

* Apache header, 2-space indent, 80-column limit (Google Python style).
* `from collections.abc import ...` for `Callable` / `Mapping` / `Sequence`;
  native `X | None` unions (the package targets Python >= 3.11, so no
  `from __future__ import annotations`).
* Tests are `<module>_test.py` next to the module, using `absl.testing`.
* One module per estimator, each with a docstring that states the theorem or
  estimator it implements and why.

## Design rules learned the hard way

* Every estimator is validated against a synthetic system with a known answer,
  never against a convention.
* A chaotic signal and a clean cycle both give unit-modulus Koopman modes over a
  short window. Do not use the Koopman spectrum to separate them; use the
  long-range autocorrelation (`periodicity.py`). Lorenz coherence 0.04 vs
  sinusoid 0.40.
* The largest Lyapunov exponent (Rosenstein) was tried and **removed**: over the
  available window the divergence curve saturates and a clean sinusoid and
  Lorenz give the same slope (~0.15/step). Do not reintroduce it without a
  longer window and a proper linear-region fit.
* The Marchenko-Pastur median at `beta = 1` is 0.6528, not 1.0. (1.0 is the
  symmetric Wigner semicircle, which is a different law.)
* A Betti-1 peak alone is not evidence of a loop: noise throws off transient
  loops. Require a long plateau (`persistent_beta_1`) *and* that it outlasts
  phase-shuffled surrogates (`_null_loop_persistence`).
* The "extra coordinate" for false nearest neighbours must use the padding-safe
  shift, not `np.roll`, which wraps and creates false neighbours.
* A multivariate stream is reduced to its leading principal components and the
  per-component reports are merged conservatively (max memory / dimension, min
  p-value, any loop). A single component under-reads the memory.
