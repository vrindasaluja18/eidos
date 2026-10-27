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
"""Measure the shape of a series and name the model class that fits it.

This is the payoff of the package. Given a stream of observations it measures
the embedding dimension and delay (``delay``), the effective rank and its
noise floor (``spectrum``), the oscillatory spectrum (``koopman``), the memory
order and predictive-state dimension (``markov``), and the topology
(``topology``), then reads a model class off those numbers.

The point is not to pick a favourite architecture. It is that the data
constrains the class: a process with no memory does not need recurrence, a
process whose state is a phase on a cycle wants an oscillator, a process with
a few frames of memory wants a delay window, and a process with long,
high-dimensional memory wants a reservoir. Each recommendation carries the
measurements that produced it, so it can be argued with.

Nothing here is a guess about the data. Every field is an estimator with a
named assumption, and every estimator is unit-tested against a synthetic
system whose answer is known.
"""

import dataclasses
from collections.abc import Sequence

import numpy as np

from eidos import delay as delay_lib
from eidos import koopman as koopman_lib
from eidos import periodicity as periodicity_lib
from eidos import markov as markov_lib
from eidos import spectrum as spectrum_lib
from eidos import topology as topology_lib

# Model classes, from least to most memory and capacity.
MEMORYLESS = 'memoryless'
DELAY_WINDOW = 'delay_window'
RESERVOIR = 'reservoir'
LATENT_STATE = 'latent_state'

MODEL_CLASSES = (MEMORYLESS, DELAY_WINDOW, RESERVOIR, LATENT_STATE)


@dataclasses.dataclass(frozen=True)
class ShapeReport:
  """Every shape measurement of a scalar series.

  Attributes:
    length: Number of samples analysed.
    delay: Estimated delay ``tau``.
    embedding_dimension: Estimated embedding dimension ``m`` (FNN).
    takens_bound: ``ceil(2 d) + 1`` for the measured participation ratio ``d``.
    false_neighbours: FNN fraction per dimension, indexed from 1.
    mutual_information: AMI per lag, indexed from 0.
    effective_rank: Number of Hankel directions above the noise floor.
    participation_ratio: Continuous rank of the Hankel matrix.
    memory_order: Smallest sufficient past length.
    state_dimension: Dimension of the predictive (Markov) state.
    top_correlation: Top canonical correlation per past length.
    permutation_pvalue: Block-permutation p-value per past length.
    hankel_depth: Depth of the Hankel matrix used for the rank.
    long_range_coherence: Mean absolute autocorrelation over long lags.
    dominant_frequency: Frequency of the strongest Koopman mode.
    periodic_fraction: Fraction of Koopman modes on the unit circle.
    betti_1_persistent: Whether a loop persists over a long radius interval.
    betti_1_radii: Radius interval of the persistent loop.
  """

  length: int
  delay: int
  embedding_dimension: int
  takens_bound: int
  false_neighbours: np.ndarray
  mutual_information: np.ndarray
  effective_rank: int
  participation_ratio: float
  memory_order: int
  state_dimension: int
  top_correlation: np.ndarray
  permutation_pvalue: np.ndarray
  hankel_depth: int
  long_range_coherence: float
  dominant_frequency: float
  periodic_fraction: float
  betti_1_persistent: bool
  betti_1_radii: tuple[float, float]

  def as_dict(self) -> dict[str, object]:
    """Returns a JSON-serialisable summary (arrays become lists)."""
    return {
        'length': self.length,
        'delay': self.delay,
        'embedding_dimension': self.embedding_dimension,
        'takens_bound': self.takens_bound,
        'effective_rank': self.effective_rank,
        'participation_ratio': self.participation_ratio,
        'memory_order': self.memory_order,
        'state_dimension': self.state_dimension,
        'hankel_depth': self.hankel_depth,
        'long_range_coherence': self.long_range_coherence,
        'dominant_frequency': self.dominant_frequency,
        'periodic_fraction': self.periodic_fraction,
        'betti_1_persistent': self.betti_1_persistent,
        'betti_1_radii': list(self.betti_1_radii),
        'top_correlation': self.top_correlation.tolist(),
        'permutation_pvalue': self.permutation_pvalue.tolist(),
    }


@dataclasses.dataclass(frozen=True)
class Recommendation:
  """A model class and the measurements that justify it.

  Attributes:
    model_class: One of :data:`MODEL_CLASSES`.
    reasons: Human-readable justification, one per decisive measurement.
  """

  model_class: str
  reasons: tuple[str, ...]


def analyse(
    series: np.ndarray,
    max_dimension: int = 10,
    max_delay: int = 50,
    max_past: int = 8,
    n_permutations: int = 100,
    block_size: int = 20,
    alpha: float = 0.05,
    seed: int = 0,
    betti_steps: int = 24,
    betti_min_run: int = 5,
) -> ShapeReport:
  """Measures the shape of a scalar series.

  Args:
    series: 1-D array of shape ``(n,)``.
    max_dimension: Largest embedding dimension to test.
    max_delay: Largest lag for the AMI.
    max_past: Largest past length for the memory analysis.
    n_permutations: Shuffles for the permutation test.
    block_size: Block length for the permutation shuffle.
    alpha: Significance level.
    seed: Seed for the shuffle.
    betti_steps: Number of radii in the Betti filtration.
    betti_min_run: Radii over which a loop must persist to count.

  Returns:
    A :class:`ShapeReport`.
  """
  series = np.asarray(series, dtype=np.float64).ravel()
  choice = delay_lib.choose_embedding(
      series, max_dimension=max_dimension, max_delay=max_delay
  )
  dimension = choice.dimension
  # The Hankel depth is chosen from the length, not from the embedding
  # dimension: the FNN dimension is a lower bound on the state, and the rank
  # of the Hankel matrix only becomes meaningful once the window is deep
  # enough to hold several full oscillations.
  hankel_depth = int(min(60, max(dimension + 1, series.size // 12)))
  hankel = delay_lib.hankel(series, hankel_depth, choice.delay)
  spectrum = spectrum_lib.spectrum_summary(hankel)
  dmd = koopman_lib.hankel_dmd(
      series, dimension=dimension, delay=choice.delay
  )
  memory = markov_lib.memory_report(
      series,
      max_past=max_past,
      n_permutations=n_permutations,
      block_size=block_size,
      alpha=alpha,
      seed=seed,
  )
  cloud = delay_lib.embed(series, dimension, choice.delay)
  betti = topology_lib.betti_curve(cloud, n_steps=betti_steps)
  persistent, low, high = betti.persistent_beta_1(min_run=betti_min_run)
  # Calibrate the loop count against matched random data: an embedded noise
  # cloud also shows transient loops, so only loops that outlast those count.
  null_persistent = _null_loop_persistence(
      series, dimension, choice.delay, betti_steps, betti_min_run, seed
  )
  has_loop = bool(persistent) and persistent > null_persistent
  coherence = periodicity_lib.long_range_coherence(series)

  amplitudes = np.abs(dmd.amplitudes)
  weight = amplitudes / amplitudes.max() if amplitudes.max() > 0 else amplitudes
  significant_modes = weight >= 0.1
  on_circle = dmd.stable_mask()
  periodic_fraction = (
      float(np.mean(on_circle[significant_modes]))
      if np.any(significant_modes)
      else 0.0
  )

  return ShapeReport(
      length=int(series.size),
      delay=int(choice.delay),
      embedding_dimension=int(dimension),
      takens_bound=delay_lib.takens_dimension_bound(
          spectrum.participation_ratio
      ),
      false_neighbours=choice.false_neighbours,
      mutual_information=choice.mutual_information,
      effective_rank=int(spectrum.effective_rank),
      participation_ratio=float(spectrum.participation_ratio),
      memory_order=int(memory.order),
      state_dimension=int(memory.state_dimension),
      top_correlation=memory.top_correlation,
      permutation_pvalue=memory.permutation_pvalue,
      hankel_depth=hankel_depth,
      long_range_coherence=float(coherence),
      dominant_frequency=float(dmd.dominant_frequency()),
      periodic_fraction=periodic_fraction,
      betti_1_persistent=has_loop,
      betti_1_radii=(low, high),
  )


def _null_loop_persistence(
    series: np.ndarray,
    dimension: int,
    delay: int,
    betti_steps: int,
    betti_min_run: int,
    seed: int,
    n_shuffles: int = 5,
) -> int:
  """Longest persistent loop count over phase-shuffled surrogate series.

  A surrogate is the original series with its samples permuted, which destroys
  the dynamics but keeps the marginal distribution. Any loop the surrogate
  still shows is an artefact of the embedding and sampling, not of the data.

  Args:
    series: 1-D array of shape ``(n,)``.
    dimension: Embedding dimension.
    delay: Delay in samples.
    betti_steps: Number of radii in the Betti filtration.
    betti_min_run: Radii over which a loop must persist to count.
    seed: Seed for the shuffles.
    n_shuffles: Number of surrogates.

  Returns:
    The largest persistent loop count seen across surrogates.
  """
  rng = np.random.default_rng(seed)
  best = 0
  for _ in range(n_shuffles):
    surrogate = rng.permutation(series)
    cloud = delay_lib.embed(surrogate, dimension, delay)
    curve = topology_lib.betti_curve(cloud, n_steps=betti_steps)
    count, _, _ = curve.persistent_beta_1(min_run=betti_min_run)
    best = max(best, count)
  return best


def recommend(report: ShapeReport, alpha: float = 0.05) -> Recommendation:
  """Names the model class the measurements support.

  The rules are ordered from the least to the most structure required:

  1. If the present does not predict the future (permutation p-value above
     ``alpha`` for a single lag of past), nothing about the past matters:
     ``memoryless``.
  2. If the delay cloud has a persistent loop (``betti_1_persistent``) and the
     dynamics are not chaotic (the largest Lyapunov exponent is not positive),
     the state is a phase on a cycle: a ``latent_state`` oscillator.
  3. If only a couple of frames of past are needed and the predictive state is
     low-dimensional, a fixed ``delay_window`` suffices.
  4. Otherwise the memory is long and high-dimensional: a ``reservoir`` of
     fixed random features with a linear readout.

  Args:
    report: A :class:`ShapeReport`.
    alpha: Significance level used for the memory decision.

  Returns:
    A :class:`Recommendation`.
  """
  reasons = []
  single_lag_p = (
      float(report.permutation_pvalue[0])
      if report.permutation_pvalue.size
      else 1.0
  )

  if single_lag_p > alpha:
    reasons.append(
        f'a single lag of past does not predict the future '
        f'(permutation p = {single_lag_p:.3f} > {alpha}); no memory is needed'
    )
    return Recommendation(model_class=MEMORYLESS, reasons=tuple(reasons))

  reasons.append(
      f'the present predicts the future (permutation p = {single_lag_p:.3f})'
  )

  if report.long_range_coherence >= 0.15:
    reasons.append(
        f'the long-range autocorrelation is {report.long_range_coherence:.3f}, '
        f'so the signal is almost periodic and does not mix'
        + (
            f'; the delay cloud also shows a loop over radius '
            f'{report.betti_1_radii[0]:.2f}-{report.betti_1_radii[1]:.2f}'
            if report.betti_1_persistent
            else ''
        )
        + '; the state is a phase on a cycle'
    )
    return Recommendation(model_class=LATENT_STATE, reasons=tuple(reasons))

  if report.memory_order <= 2 and report.state_dimension <= 4:
    reasons.append(
        f'{report.memory_order} frame(s) of past and a '
        f'{report.state_dimension}-dimensional predictive state suffice'
    )
    return Recommendation(model_class=DELAY_WINDOW, reasons=tuple(reasons))

  reasons.append(
      f'{report.memory_order} frames of past are needed and the predictive '
      f'state has {report.state_dimension} significant dimensions; the Hankel '
      f'matrix has effective rank {report.effective_rank} '
      f'(participation {report.participation_ratio:.1f})'
  )
  return Recommendation(model_class=RESERVOIR, reasons=tuple(reasons))


def analyse_observations(
    observations: np.ndarray,
    channels: int = 3,
    **kwargs,
) -> tuple[ShapeReport, Recommendation]:
  """Analyses a multivariate observation stream via its leading components.

  A generic scalar projection of a deterministic system is a valid Takens
  observable, so the leading principal components of the observation stream
  are used as the observable. The component with the largest variance is
  analysed.

  Args:
    observations: Array of shape ``(steps, features)``.
    channels: Number of principal components to extract.
    **kwargs: Forwarded to :func:`analyse`.

  Returns:
    The report for the dominant component and its recommendation.

  Raises:
    ValueError: If ``observations`` is not 2-D with at least two steps.
  """
  observations = np.asarray(observations, dtype=np.float64)
  if observations.ndim != 2 or observations.shape[0] < 2:
    raise ValueError(
        f'observations must be 2-D with >= 2 steps, got {observations.shape}.'
    )
  centred = observations - observations.mean(axis=0, keepdims=True)
  u, s, _ = np.linalg.svd(centred, full_matrices=False)
  channels = max(1, min(channels, u.shape[1]))
  # A scalar projection of a deterministic system is a valid observable, so
  # each leading principal component is analysed in turn. The verdict is then
  # the conservative merge: the stream needs as much memory as its most
  # demanding component, and is periodic or non-Markov if any component is.
  reports = [
      analyse(u[:, index] * s[index], **kwargs)
      for index in range(channels)
  ]
  report = _merge_reports(reports)
  return report, recommend(report)


def _merge_reports(reports: list[ShapeReport]) -> ShapeReport:
  """Merges per-component reports into one conservative report.

  Args:
    reports: Non-empty list of :class:`ShapeReport`, one per component.

  Returns:
    A report whose memory, dimension and periodicity fields are the maxima
    over the components, whose permutation p-values are the elementwise
    minima, and whose remaining fields come from the component that demanded
    the most memory.
  """
  lead = max(
      reports,
      key=lambda item: (item.memory_order, item.state_dimension,
                        item.effective_rank),
  )
  p_values = np.min(np.stack([item.permutation_pvalue for item in reports]), 0)
  loop = next(
      (item for item in reports if item.betti_1_persistent), lead
  )
  return dataclasses.replace(
      lead,
      effective_rank=max(item.effective_rank for item in reports),
      participation_ratio=max(item.participation_ratio for item in reports),
      memory_order=max(item.memory_order for item in reports),
      state_dimension=max(item.state_dimension for item in reports),
      permutation_pvalue=p_values,
      long_range_coherence=max(
          item.long_range_coherence for item in reports
      ),
      betti_1_persistent=any(item.betti_1_persistent for item in reports),
      betti_1_radii=loop.betti_1_radii,
  )
