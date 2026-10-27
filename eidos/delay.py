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
"""Delay embedding of a scalar or vector observation stream.

Takens (1981) and Sauer, Yorke & Casdagli (1991): for a smooth deterministic
system whose attractor has box-counting dimension ``d``, stacking ``m > 2d``
delayed samples of a generic scalar observation is a diffeomorphism onto the
hidden state manifold. The delays are not a trick -- they are the literal
coordinate chart of the hidden state.

The two constants are read off the data, not assumed:

* the delay ``tau`` is the first minimum of the average mutual information of
  the signal (Fraser & Swinney, 1986), the first lag at which a sample stops
  telling you about the next one;
* the dimension ``m`` is the first embedding dimension at which the fraction
  of false nearest neighbours drops below a threshold (Kennel, Brown &
  Abarbanel, 1992), the first dimension at which the cloud stops unfolding.

Both estimators are O(N * m) and fit comfortably in 8 GB with a CPU.
"""

import dataclasses

import numpy as np
import scipy.spatial


def embed(series: np.ndarray, dimension: int, delay: int = 1) -> np.ndarray:
  """Builds a delay (Takens) embedding of a scalar series.

  Args:
    series: 1-D array of shape ``(n,)``.
    dimension: Embedding dimension ``m``.
    delay: Delay in samples ``tau``.

  Returns:
    Array of shape ``(n - (m - 1) * tau, m)`` whose row ``i`` is
    ``[x[i], x[i + tau], ..., x[i + (m - 1) * tau]]``.

  Raises:
    ValueError: If the series is too short for the requested embedding, or
      the embedding parameters are not positive integers.
  """
  series = np.asarray(series, dtype=np.float64).ravel()
  if dimension < 1:
    raise ValueError(f'dimension must be >= 1, got {dimension}.')
  if delay < 1:
    raise ValueError(f'delay must be >= 1, got {delay}.')
  span = (dimension - 1) * delay
  if series.size <= span:
    raise ValueError(
        f'series of length {series.size} is too short for dimension '
        f'{dimension} and delay {delay} (needs > {span} samples).'
    )
  count = series.size - span
  index = np.arange(dimension)[None, :] * delay + np.arange(count)[:, None]
  return series[index]


def hankel(series: np.ndarray, dimension: int, delay: int = 1) -> np.ndarray:
  """Builds the Hankel matrix of a delay embedding.

  The matrix is ``(m, N)`` with column ``i`` the delay vector at time ``i``.
  Its rank equals the number of distinct complex exponentials in the signal
  (a real sinusoid contributes two), which is the fact used by ``spectrum``
  and ``koopman`` to read off the number of oscillatory modes.

  Args:
    series: 1-D array of shape ``(n,)``.
    dimension: Embedding dimension ``m`` (the number of rows).
    delay: Delay in samples ``tau``.

  Returns:
    Array of shape ``(m, n - (m - 1) * tau)``.
  """
  return embed(series, dimension, delay).T


def _first_minimum(values: np.ndarray) -> int:
  """Returns the index of the first interior local minimum of ``values``."""
  for i in range(1, values.size - 1):
    if values[i] < values[i - 1] and values[i] <= values[i + 1]:
      return i
  return int(np.argmin(values))


def average_mutual_information(
    series: np.ndarray, max_delay: int = 100, bins: int = 32
) -> np.ndarray:
  """Average mutual information of a series against its lags.

  Args:
    series: 1-D array of shape ``(n,)``.
    max_delay: Largest lag to evaluate.
    bins: Number of histogram bins per axis.

  Returns:
    Array ``ami`` of shape ``(max_delay + 1,)`` with ``ami[tau]`` the average
    mutual information in bits between ``x[t]`` and ``x[t + tau]``. The
    ``tau = 0`` entry is the signal's own entropy.

  Raises:
    ValueError: If the series is shorter than ``max_delay + 2`` samples.
  """
  series = np.asarray(series, dtype=np.float64).ravel()
  max_delay = min(max_delay, series.size - 2)
  if max_delay < 1:
    raise ValueError(
        f'series of length {series.size} is too short for mutual information.'
    )
  out = np.empty(max_delay + 1, dtype=np.float64)
  for tau in range(max_delay + 1):
    a = series[: series.size - tau]
    b = series[tau:]
    hist, x_edges, y_edges = np.histogram2d(a, b, bins=bins)
    p_joint = hist / hist.sum()
    p_a = p_joint.sum(axis=1, keepdims=True)
    p_b = p_joint.sum(axis=0, keepdims=True)
    denom = p_a * p_b
    mask = p_joint > 0
    out[tau] = np.sum(
        p_joint[mask] * np.log2(p_joint[mask] / denom[mask])
    )
  return out


def estimate_delay(
    series: np.ndarray, max_delay: int = 100, bins: int = 32
) -> int:
  """Estimates the delay ``tau`` as the first minimum of the AMI.

  Args:
    series: 1-D array of shape ``(n,)``.
    max_delay: Largest lag to evaluate.
    bins: Number of histogram bins per axis.

  Returns:
    The estimated delay, at least 1.
  """
  ami = average_mutual_information(series, max_delay=max_delay, bins=bins)
  if ami.size < 3:
    return 1
  return max(1, _first_minimum(ami))


def _temporal_neighbours(
    embedded: np.ndarray, tau: int, candidates: int = 50
) -> np.ndarray:
  """Index of the nearest neighbour of each point, excluding time neighbours.

  Points within ``tau`` of each other along the trajectory are excluded so
  that the "neighbour" is a genuine recurrence rather than the next sample. A
  generous candidate set is requested because for a smooth flow many of the
  closest points are temporal neighbours that will be discarded.

  Args:
    embedded: Delay-embedded points of shape ``(count, dimension)``.
    tau: Delay used for the embedding (the exclusion radius in samples).
    candidates: Number of nearest neighbours to consider per point.

  Returns:
    Integer array of shape ``(count,)``.
  """
  tree = scipy.spatial.cKDTree(embedded)
  k = min(candidates, embedded.shape[0])
  _, neighbours = tree.query(embedded, k=k)
  neighbours = np.atleast_2d(neighbours)
  rows = np.arange(embedded.shape[0])[:, None]
  too_close = np.abs(neighbours - rows) <= tau
  neighbours = np.where(too_close, -1, neighbours)
  has_valid = np.any(neighbours >= 0, axis=1)
  best = np.argmax(neighbours >= 0, axis=1)
  result = neighbours[np.arange(embedded.shape[0]), best]
  # When every candidate is a temporal neighbour the embedding is too dense to
  # judge; fall back to the farthest candidate so the point is not counted as
  # a spurious false neighbour.
  return np.where(has_valid, result, neighbours[:, -1]).astype(np.int64)


def false_nearest_neighbours(
    series: np.ndarray,
    max_dimension: int = 10,
    delay: int = 1,
    rtol: float = 15.0,
    atol: float = 2.0,
) -> np.ndarray:
  """Fraction of false nearest neighbours per embedding dimension.

  A point's neighbour in dimension ``m`` is *false* if unfolding to
  ``m + 1`` makes it jump by more than a fraction ``rtol`` of the attractor
  size (Kennel et al., 1992). The first ``m`` at which the fraction is near
  zero is the embedding dimension.

  Args:
    series: 1-D array of shape ``(n,)``.
    max_dimension: Largest dimension to test.
    delay: Delay in samples.
    rtol: Relative distance threshold (the classic default is 15).
    atol: Absolute threshold in units of the series standard deviation.

  Returns:
    Array ``fnn`` of shape ``(max_dimension,)`` with ``fnn[m - 1]`` the
    fraction of false nearest neighbours in dimension ``m``.

  Raises:
    ValueError: If the series is too short for ``max_dimension``.
  """
  series = np.asarray(series, dtype=np.float64).ravel()
  if series.size <= max_dimension * delay:
    raise ValueError(
        f'series of length {series.size} is too short for max_dimension '
        f'{max_dimension} at delay {delay}.'
    )
  scale = float(np.std(series))
  out = np.empty(max_dimension, dtype=np.float64)
  for m in range(1, max_dimension + 1):
    embedded = embed(series, m, delay)
    # The extra coordinate that dimension m + 1 would add, aligned with the
    # rows of `embedded`. The final `delay` rows have no such coordinate; they
    # are padded with the last value so the wrap-around never creates a
    # spurious false neighbour.
    shifted = np.full(embedded.shape[0], series[-1])
    valid = series[m * delay :]
    shifted[: valid.size] = valid[: embedded.shape[0]]
    if m == 1:
      # In one dimension every neighbour is the same coordinate, so nothing
      # can be judged false; report 1.0 as the trivial upper bound.
      out[m - 1] = 1.0
      continue
    idx = _temporal_neighbours(embedded, delay)
    d_m = np.linalg.norm(embedded - embedded[idx], axis=1)
    extra = np.abs(shifted - shifted[idx])
    denom = np.where(d_m > 0, d_m, np.inf)
    false_ratio = extra / denom > rtol
    false_abs = extra > atol * scale
    out[m - 1] = float(np.mean(false_ratio | false_abs))
  return out


def estimate_dimension(
    series: np.ndarray,
    max_dimension: int = 10,
    delay: int | None = None,
    threshold: float = 0.05,
) -> int:
  """Estimates the embedding dimension as the first FNN minimum below a cutoff.

  Args:
    series: 1-D array of shape ``(n,)``.
    max_dimension: Largest dimension to test.
    delay: Delay in samples; if ``None`` it is estimated from the AMI.
    threshold: FNN fraction at or below which the dimension is accepted.

  Returns:
    The estimated embedding dimension, at least 2.
  """
  if delay is None:
    delay = estimate_delay(series)
  fnn = false_nearest_neighbours(
      series, max_dimension=max_dimension, delay=delay
  )
  below = np.flatnonzero(fnn <= threshold)
  if below.size:
    return int(below[0] + 1)
  return int(np.argmin(fnn) + 1)


def takens_dimension_bound(attractor_dimension: float) -> int:
  """Returns the Takens bound ``ceil(2 * d) + 1`` for attractor dimension ``d``.

  Args:
    attractor_dimension: Box-counting (or correlation) dimension of the
      attractor.

  Returns:
    The smallest integer strictly greater than ``2 * d``.
  """
  if attractor_dimension < 0:
    raise ValueError(
        f'attractor_dimension must be non-negative, got {attractor_dimension}.'
    )
  return int(np.floor(2.0 * attractor_dimension)) + 1


@dataclasses.dataclass(frozen=True)
class EmbeddingChoice:
  """A data-chosen delay embedding.

  Attributes:
    delay: Estimated delay ``tau``.
    dimension: Estimated embedding dimension ``m``.
    false_neighbours: FNN fraction per dimension, indexed from 1.
    mutual_information: AMI per lag, indexed from 0.
  """

  delay: int
  dimension: int
  false_neighbours: np.ndarray
  mutual_information: np.ndarray


def choose_embedding(
    series: np.ndarray,
    max_dimension: int = 10,
    max_delay: int = 100,
    threshold: float = 0.05,
) -> EmbeddingChoice:
  """Chooses ``(delay, dimension)`` from the data via AMI and FNN.

  Args:
    series: 1-D array of shape ``(n,)``.
    max_dimension: Largest dimension to test.
    max_delay: Largest lag for the AMI.
    threshold: FNN fraction at or below which the dimension is accepted.

  Returns:
    An :class:`EmbeddingChoice`.
  """
  ami = average_mutual_information(series, max_delay=max_delay)
  delay = max(1, _first_minimum(ami)) if ami.size >= 3 else 1
  fnn = false_nearest_neighbours(
      series, max_dimension=max_dimension, delay=delay
  )
  below = np.flatnonzero(fnn <= threshold)
  dimension = int(below[0] + 1) if below.size else int(np.argmin(fnn) + 1)
  return EmbeddingChoice(
      delay=delay,
      dimension=dimension,
      false_neighbours=fnn,
      mutual_information=ami,
  )
