# Copyright 2026 Vrinda Saluja
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""How much past is enough: the dimension of a sufficient (Markov) state.

A state is Markov if the future is conditionally independent of the past
given the present. For a scalar observation stream, the testable proxy is the
canonical correlation between a window of the past and a window of the future.
The number of past lags after which adding another lag stops raising the
canonical correlations is the order of the memory; the number of significant
canonical correlations is the dimension of the state that carries it.

Significance is decided two ways, both classical:

* Bartlett's large-sample chi-square test for how many canonical correlations
  are non-zero (Bartlett, 1941), which assumes i.i.d. rows; and
* a block permutation test, which does not, and is the honest choice when the
  samples are autocorrelated.

The two can disagree, and when they do the permutation result is reported as
primary.
"""

import dataclasses

import numpy as np
import scipy.stats

from eidos import delay as delay_lib


def _whitening(matrix: np.ndarray, ridge: float) -> np.ndarray:
  """Returns ``C^{-1/2}`` for a symmetric PSD matrix from its spectrum.

  Args:
    matrix: Symmetric positive semi-definite matrix.
    ridge: Floor applied to eigenvalues before inversion.

  Returns:
    The inverse square root, symmetrically.
  """
  values, vectors = np.linalg.eigh(matrix)
  values = np.clip(values, ridge, None)
  return (vectors / np.sqrt(values)[None, :]) @ vectors.T


def canonical_correlations(
    past: np.ndarray, future: np.ndarray, ridge: float = 1e-8
) -> np.ndarray:
  """Canonical correlations between two multivariate samples.

  Args:
    past: Array of shape ``(p, n)``, one column per time step.
    future: Array of shape ``(q, n)``, one column per time step.
    ridge: Regularisation floor for the whitening step.

  Returns:
    Canonical correlations in descending order, of length ``min(p, q)``.

  Raises:
    ValueError: If the inputs are not 2-D with matching column counts.
  """
  past = np.asarray(past, dtype=np.float64)
  future = np.asarray(future, dtype=np.float64)
  if past.ndim != 2 or future.ndim != 2:
    raise ValueError('past and future must both be 2-D.')
  if past.shape[1] != future.shape[1]:
    raise ValueError(
        f'past and future must share the sample axis: {past.shape} vs '
        f'{future.shape}.'
    )
  n = past.shape[1]
  x = past - past.mean(axis=1, keepdims=True)
  y = future - future.mean(axis=1, keepdims=True)
  scale = max(n - 1, 1)
  cxx = x @ x.T / scale
  cyy = y @ y.T / scale
  cxy = x @ y.T / scale
  # Ridge the scale of each block to keep whitening well conditioned.
  cxx = cxx + ridge * np.trace(cxx) / max(cxx.shape[0], 1) * np.eye(
      cxx.shape[0]
  )
  cyy = cyy + ridge * np.trace(cyy) / max(cyy.shape[0], 1) * np.eye(
      cyy.shape[0]
  )
  operator = _whitening(cxx, ridge) @ cxy @ _whitening(cyy, ridge)
  singular = np.linalg.svd(operator, compute_uv=False)
  return np.clip(singular, 0.0, 1.0)


def bartlett_significant_count(
    correlations: np.ndarray, n: int, alpha: float = 0.05
) -> int:
  """Number of canonical correlations declared non-zero by Bartlett's test.

  Sequentially tests whether the smallest ``s`` canonical correlations are
  jointly zero using the chi-square approximation, and returns the count that
  survive.

  Args:
    correlations: Canonical correlations in descending order.
    n: Number of samples (columns) used to estimate them.
    alpha: Significance level.

  Returns:
    The number of significant canonical correlations.
  """
  correlations = np.asarray(correlations, dtype=np.float64)
  p = correlations.size
  q = correlations.size
  for k in range(p):
    # Test H0: correlations k..p-1 are zero (i.e. rank <= k).
    tail = correlations[k:]
    statistic = -(n - 1 - (p + q + 1) / 2.0) * np.sum(np.log1p(-tail**2))
    dof = (p - k) * (q - k)
    if dof <= 0:
      return k
    p_value = scipy.stats.chi2.sf(statistic, dof)
    if p_value > alpha:
      return k
  return p


def _block_permutation(
    n: int, block_size: int, rng: np.random.Generator
) -> np.ndarray:
  """A permutation of ``range(n)`` that only reorders contiguous blocks.

  Args:
    n: Number of samples.
    block_size: Block length; the final block may be shorter.
    rng: Random generator.

  Returns:
    An index array of length ``n``.
  """
  blocks = [
      np.arange(start, min(start + block_size, n))
      for start in range(0, n, block_size)
  ]
  order = rng.permutation(len(blocks))
  return np.concatenate([blocks[i] for i in order])


def block_permutation_pvalue(
    past: np.ndarray,
    future: np.ndarray,
    n_permutations: int = 200,
    block_size: int = 20,
    statistic: str = 'top',
    seed: int | None = 0,
) -> float:
  """Permutation p-value for the past/future association.

  The future is shuffled in contiguous blocks so that its short-range
  autocorrelation is preserved under the null; only the alignment between
  past and future is destroyed.

  Args:
    past: Array of shape ``(p, n)``.
    future: Array of shape ``(q, n)``.
    n_permutations: Number of shuffles.
    block_size: Block length for the circular block shuffle.
    statistic: ``'top'`` uses the largest canonical correlation; ``'sum'``
      uses the sum of squared canonical correlations.
    seed: Seed for the shuffle.

  Returns:
    A p-value in ``(0, 1]``.

  Raises:
    ValueError: If ``statistic`` is unknown.
  """
  if statistic not in ('top', 'sum'):
    raise ValueError(f'unknown statistic {statistic!r}.')
  past = np.asarray(past, dtype=np.float64)
  future = np.asarray(future, dtype=np.float64)
  n = past.shape[1]
  rng = np.random.default_rng(seed)

  def summarise(correlations: np.ndarray) -> float:
    return correlations.max() if statistic == 'top' else float(
        np.sum(correlations**2)
    )

  observed = summarise(canonical_correlations(past, future))
  exceed = 0
  for _ in range(n_permutations):
    index = _block_permutation(n, block_size, rng)
    shuffled = future[:, index]
    if summarise(canonical_correlations(past, shuffled)) >= observed:
      exceed += 1
  return (1 + exceed) / (1 + n_permutations)


def memory_report(
    series: np.ndarray,
    max_past: int = 12,
    future_dim: int = 1,
    n_permutations: int = 100,
    block_size: int = 20,
    alpha: float = 0.05,
    seed: int | None = 0,
) -> 'MemoryReport':
  """Measures how much past a scalar series needs to predict its future.

  For each past length ``k`` the top canonical correlation and the count of
  significant correlations are computed, together with a block-permutation
  p-value for the association.

  Args:
    series: 1-D array of shape ``(n,)``.
    max_past: Largest past length to consider.
    future_dim: Number of future samples to predict jointly.
    n_permutations: Shuffles for the permutation test.
    block_size: Block length for the shuffle.
    alpha: Significance level for Bartlett's test.
    seed: Seed for the shuffle.

  Returns:
    A :class:`MemoryReport`.

  Raises:
    ValueError: If the series is too short.
  """
  series = np.asarray(series, dtype=np.float64).ravel()
  if series.size <= max_past + future_dim:
    raise ValueError(
        f'series of length {series.size} is too short for max_past '
        f'{max_past} and future_dim {future_dim}.'
    )
  count = series.size - max_past - future_dim + 1
  future = delay_lib.embed(series[max_past:], future_dim, 1).T
  future = future[:, :count]
  top = np.empty(max_past, dtype=np.float64)
  significant = np.empty(max_past, dtype=np.int64)
  p_values = np.empty(max_past, dtype=np.float64)
  for k in range(1, max_past + 1):
    past = delay_lib.embed(series[max_past - k :], k, 1).T[:, :count]
    correlations = canonical_correlations(past, future)
    top[k - 1] = correlations[0]
    significant[k - 1] = bartlett_significant_count(
        correlations, count, alpha=alpha
    )
    p_values[k - 1] = block_permutation_pvalue(
        past,
        future,
        n_permutations=n_permutations,
        block_size=block_size,
        seed=seed,
    )
  return MemoryReport(
      top_correlation=top,
      significant_count=significant,
      permutation_pvalue=p_values,
      order=sufficient_order(top, p_values, alpha=alpha),
      state_dimension=int(significant[
          max(0, sufficient_order(top, p_values, alpha=alpha) - 1)
      ]),
  )


def sufficient_order(
    top_correlation: np.ndarray,
    permutation_pvalue: np.ndarray,
    alpha: float = 0.05,
    tolerance: float = 0.02,
) -> int:
  """Smallest past length whose further extension stops helping.

  Args:
    top_correlation: Top canonical correlation per past length.
    permutation_pvalue: Permutation p-value per past length.
    alpha: Significance level.
    tolerance: Improvement below which the last lag is deemed unhelpful.

  Returns:
    The sufficient order, at least 1.
  """
  top_correlation = np.asarray(top_correlation, dtype=np.float64)
  permutation_pvalue = np.asarray(permutation_pvalue, dtype=np.float64)
  for k in range(1, top_correlation.size):
    if (
        top_correlation[k] - top_correlation[k - 1] < tolerance
        or permutation_pvalue[k] > alpha
    ):
      return k
  return int(top_correlation.size)


@dataclasses.dataclass(frozen=True)
class MemoryReport:
  """How much past a series needs, measured from the data.

  Attributes:
    top_correlation: Top canonical correlation per past length (index 0 is
      past length 1).
    significant_count: Number of significant canonical correlations per past
      length, from Bartlett's test.
    permutation_pvalue: Block-permutation p-value per past length.
    order: Smallest sufficient past length.
    state_dimension: Number of significant canonical correlations at the
      sufficient order, i.e. the dimension of the predictive state.
  """

  top_correlation: np.ndarray
  significant_count: np.ndarray
  permutation_pvalue: np.ndarray
  order: int
  state_dimension: int
