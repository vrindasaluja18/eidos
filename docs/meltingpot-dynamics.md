# Reading the shape of a substrate

This page describes `meltingpot.utils.dynamics`, a small library that measures
the mathematical shape of an observation stream and, from those measurements
alone, names the model class that can represent it. Nothing here is trained and
nothing needs a GPU: every quantity is a closed-form or spectral computation on
`numpy` and `scipy`, and the whole pipeline runs on a laptop CPU in seconds.

## Why measure instead of assume

It is tempting to pick a model family by convention. If a stream looks
"Euclidean", reach for a linear filter; if it looks "periodic", reach for an
oscillator. The trouble is that these labels are assumptions about the data, not
properties of it, and a bounded chaotic signal will happily imitate a cycle over
any short window. The approach here inverts that: do not guess the class, and do
not trust a label. Compute the invariants and let them decide.

> The shape tells you the model class. You don't guess. You compute. Then you
> build.

Each measurement below is a classical invariant with a known meaning. Together
they answer one question: how much of the past does the future actually need,
and of what kind?

## The measurements

| Module | Question | Invariant |
| --- | --- | --- |
| `delay` | What lag, and how many coordinates, unfold the attractor? | Average mutual information (first minimum) and false nearest neighbours |
| `spectrum` | How many independent directions are there? | Hankel effective rank at the Gavish-Donoho optimal hard threshold |
| `koopman` | What frequencies and growth rates are present? | Dynamic mode decomposition eigenvalues |
| `markov` | How many past frames predict the future? | Past/future canonical correlations, with a block-permutation test |
| `periodicity` | Does the signal mix, or is it almost periodic? | Long-range autocorrelation |
| `topology` | Is the state a cycle or a filled region? | Betti numbers of the delay cloud over a Rips filtration |
| `shapes` | Which model class fits? | The above, merged into one recommendation |

### Delay and dimension (`delay`)

Takens' theorem says a single scalar observable, delayed by `tau` and stacked
`m` times, reconstructs the attractor if `m` is large enough. The two standard
ways to choose `tau` and `m` are used here: the first minimum of the average
mutual information gives `tau`, and the fraction of false nearest neighbours
gives `m`. For Lorenz-63 this recovers `tau = 16`, `m = 3`, as it should.

### Effective rank (`spectrum`)

Stack the series into a Hankel matrix and count the singular values that rise
above the noise. The cut is not a guess: Gavish and Donoho (2014) derive the
optimal hard threshold `omega(beta) * median(singular value)` for a matrix of
aspect ratio `beta`, where `omega` comes from the median of the Marchenko-Pastur
distribution. A pure sinusoid gives rank 2, a sum of two sinusoids rank 4,
white noise rank 0.

### Koopman modes (`koopman`)

Dynamic mode decomposition diagonalises the best-fit linear propagator of the
data and returns eigenvalues on the unit disk. An eigenvalue's angle is a
frequency, its modulus a growth rate. For a clean oscillation the significant
modes sit on the unit circle; for a transient they sit inside it.

### Memory and state dimension (`markov`)

The right question is not "how long is the memory" but "how large a state makes
the process Markov". Canonical correlation analysis between a window of the past
and a window of the future answers it directly: the number of past frames at
which the correlation stops rising is the memory order, and the number of
significant correlations there is the state dimension. A block-permutation test
turns "significant" into a p-value, so an i.i.d. stream is correctly read as
having no memory at all.

### Periodicity versus chaos (`periodicity`)

This is where a naive reading goes wrong. Both a sine wave and the Lorenz
attractor produce Koopman modes of modulus one over a short window, because a
bounded chaotic signal does not grow. The honest separator is how the
autocorrelation decays over long lags. A signal supported on finitely many
frequencies is almost periodic and its autocorrelation does not decay; a mixing
signal's autocorrelation goes to zero. The mean absolute autocorrelation over
the second quarter of the lags separates them cleanly: sinusoid `0.40`, two
sinusoids `0.28`, Lorenz-63 `0.04`, white noise `0.01`.

### Topology (`topology`)

To tell a cycle from a filled blob, build the Rips complex of the delay cloud
and compute its Betti numbers over GF(2). A noisy cloud throws off short-lived
spurious loops, so a loop is only counted if it survives over a long interval of
radii, and only if it outlasts the loops that phase-shuffled surrogates of the
same data produce. The circle passes; a Gaussian blob does not.

## The recommendation

`shapes.recommend` turns the measurements into one of four model classes, from
the least to the most structure required:

1. `memoryless` - a single lag of past does not predict the future.
2. `latent_state` - the signal is almost periodic and does not mix; the state is
   a phase on a cycle.
3. `delay_window` - a couple of past frames and a low-dimensional predictive
   state suffice.
4. `reservoir` - the memory is long and high-dimensional.

```python
from meltingpot.utils.dynamics import rollout, shapes

rollout_data = rollout.collect_rollout('coop_mining', num_steps=1500)
report, recommendation = shapes.analyse_observations(rollout_data.observations)

print(recommendation.model_class)
for reason in recommendation.reasons:
  print(' -', reason)
```

On the built-in substrates the pipeline reads each stream from its delay cloud,
its Hankel rank, its past/future correlations and its long-range
autocorrelation, and reports the class it supports. The recommendation is always
accompanied by the numbers that produced it, so it can be checked rather than
believed.

## Cost

Everything is classical: SVDs, FFTs, canonical correlations, and a small linear
algebra over GF(2). A 1500-step rollout of a built-in substrate is analysed in
about ten seconds and under a gigabyte of RAM, with no GPU. The test suite runs
in well under a minute.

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
