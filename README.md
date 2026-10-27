# eidos

Measure the shape of a time series, then name the model class it needs.

Most modelling starts from a label. A series is called "Euclidean", or
"Markov", or "low-rank", and a model family is chosen from the label. This
package inverts that: it measures the actual mathematical invariants of the
data and names the least structured model that can represent it.

> The shape tells you the model class. You don't guess. You compute. Then you
> build.

Nothing is trained and nothing needs a GPU. Every quantity is a closed-form or
spectral computation on `numpy` and `scipy`, and the whole pipeline runs on a
laptop CPU in seconds.

## The question it answers

How much of the past does the future actually need, and of what kind? That is
the only thing a sequence model's architecture has to get right, and it is a
property of the data, not a matter of taste.

| Module | Question | Invariant |
| --- | --- | --- |
| `delay` | What lag and how many coordinates unfold the attractor? | Average mutual information; false nearest neighbours |
| `spectrum` | How many independent directions are there? | Hankel effective rank at the Gavish-Donoho optimal hard threshold |
| `koopman` | What frequencies and growth rates are present? | Dynamic mode decomposition eigenvalues |
| `markov` | How many past frames predict the future? | Past/future canonical correlations, with a block-permutation test |
| `periodicity` | Does the signal mix, or is it almost periodic? | Long-range autocorrelation |
| `topology` | Is the state a cycle or a filled region? | Betti numbers of the delay cloud over a Rips filtration |
| `shapes` | Which model class fits? | The above, merged into one recommendation |

Every estimator is validated against a synthetic system whose answer is known,
not against a convention. The recommendation is always accompanied by the
numbers that produced it, so it can be checked rather than believed.

## Why not assume

A bounded chaotic signal will happily imitate a cycle over any short window: its
Koopman modes sit on the unit circle, because it does not grow. The honest
separator is how the autocorrelation decays over long lags. On the second
quarter of the lags, the mean absolute autocorrelation is:

| signal | coherence |
| --- | --- |
| sinusoid | 0.40 |
| two sinusoids (torus) | 0.28 |
| Lorenz-63 | 0.04 |
| white noise | 0.01 |

That single number, plus the loop structure of the delay cloud, is what keeps a
chaotic signal from being mislabelled as an oscillator.

## Install

```bash
git clone https://github.com/vrindasaluja18/eidos
cd eidos
pip install -e .[test]
pytest -q                       # 81 tests, under a minute
```

The Melting Pot integration test (`tests/rollout_test.py`) skips itself when
`meltingpot` is not installed, so the suite runs anywhere.

## Use

```python
import numpy as np
from eidos import shapes

t = np.linspace(0.0, 40.0, 2000, endpoint=False)
stream = np.sin(2 * np.pi * 0.7 * t)          # a clean oscillator

report, recommendation = shapes.analyse_observations(stream[:, None])
print(recommendation.model_class)             # latent_state
for reason in recommendation.reasons:
  print(' -', reason)
```

Each estimator is also usable on its own:

```python
import numpy as np
from eidos import delay, spectrum, markov, periodicity, topology

series = np.random.default_rng(0).standard_normal(2000)

choice = delay.choose_embedding(series)   # (tau, m) from AMI + false neighbours
print(choice.delay, choice.dimension)

cloud = delay.embed(series, choice.dimension, choice.delay)
spectrum.effective_rank(cloud)            # directions above the noise floor
markov.memory_report(series)              # memory order and state dimension
periodicity.long_range_coherence(series)
topology.betti_curve(cloud, n_steps=8)    # Betti numbers over a Rips filtration
```

## The four classes

`shapes.recommend` maps the measurements to the least structure that can fit:

1. `memoryless` - a single lag of past does not predict the future.
2. `latent_state` - the signal is almost periodic and does not mix; the state is
   a phase on a cycle.
3. `delay_window` - a couple of past frames and a low-dimensional predictive
   state suffice.
4. `reservoir` - the memory is long and high-dimensional.

## What was measured, and what was thrown away

Two decisions are worth stating, because both were made by measurement rather
than preference.

**The Lyapunov exponent was removed.** A Rosenstein largest-Lyapunov-exponent
estimator was written first, as the textbook discriminator between chaos and a
cycle. Over the available window the divergence curve saturates, and a clean
sinusoid and Lorenz-63 give the same slope (~0.15/step). The number cannot
discriminate, so it is not shipped. The long-range autocorrelation replaces it,
with a clean gap (0.40 vs 0.04).

**A Betti-1 peak is not evidence of a loop.** Noise throws off transient loops.
A loop is only counted if it survives over a long interval of radii *and*
outlasts the loops that phase-shuffled surrogates of the same data produce.

## Cost

SVDs, FFTs, canonical correlations, and a small linear algebra over GF(2). A
1500-step stream is analysed in about ten seconds and under a gigabyte of RAM,
with no GPU.

## Melting Pot

The package began as a contribution to
[Melting Pot](https://github.com/google-deepmind/meltingpot). `rollout.py`
adapts a Melting Pot substrate into an observation stream, and the original
patch is preserved in [`meltingpot-patch/`](meltingpot-patch/):

```bash
git clone https://github.com/google-deepmind/meltingpot && cd meltingpot
git checkout -b dynamics-shape-measurements
git apply /path/to/eidos/meltingpot-patch/dynamics.patch
python -m pytest meltingpot/utils/dynamics -q
```

## References

*   Takens, F. (1981). Detecting strange attractors in turbulence.
*   Fraser, A. M., and Swinney, H. L. (1986). Independent coordinates for
    strange attractors from mutual information.
*   Kennel, M. B., Brown, R., and Abarbanel, H. D. I. (1992). Determining
    embedding dimension for phase-space reconstruction using a geometrical
    construction.
*   Gavish, M., and Donoho, D. L. (2014). The optimal hard threshold for
    singular values is `4/sqrt(3)`.
*   Schmid, P. J. (2010). Dynamic mode decomposition of numerical and
    experimental data.
*   Edelsbrunner, H., Letscher, D., and Zomorodian, A. (2002). Topological
    persistence and simplification.

## License

Apache-2.0. See [LICENSE](LICENSE).
