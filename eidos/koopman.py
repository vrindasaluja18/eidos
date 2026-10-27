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
"""Dynamic mode decomposition: the linear operator behind nonlinear data.

The Koopman operator advances *observables* of a system one step in time. It
is linear even when the system is not. On a finite trajectory it is recovered
by dynamic mode decomposition (Schmid, 2010; Tu et al., 2014): least squares
for ``X2 ~ A X1``, projected onto the leading left singular subspace of
``X1``.

Applied to the Hankel matrix of a scalar series, DMD (Hankel-DMD) recovers the
frequencies and growth rates of the underlying oscillators: the eigenvalues
``mu`` of the reduced operator give frequency ``angle(mu) / (2 pi dt)`` and
growth ``log|mu| / dt``. Eigenvalues on the unit circle mean neutral
oscillation; inside means decay; outside means growth. This is the honest
test of whether a system is oscillatory, dissipative, or diverging -- read off
the data, not assumed.
"""

import dataclasses

import numpy as np

from eidos import delay as delay_lib


def dmd(
    snapshots: np.ndarray,
    rank: int | None = None,
) -> 'DMDResult':
  """Exact dynamic mode decomposition of a snapshot sequence.

  Args:
    snapshots: 2-D array of shape ``(dim, steps)``; column ``t`` is the state
      at time ``t``.
    rank: Truncation rank for the SVD of ``X1``; if ``None`` the full rank is
      used (capped at the smaller dimension).

  Returns:
    A :class:`DMDResult`.

  Raises:
    ValueError: If ``snapshots`` is not 2-D or has fewer than two columns.
  """
  snapshots = np.asarray(snapshots, dtype=np.float64)
  if snapshots.ndim != 2:
    raise ValueError(f'snapshots must be 2-D, got shape {snapshots.shape}.')
  if snapshots.shape[1] < 2:
    raise ValueError('need at least two snapshots.')
  x1 = snapshots[:, :-1]
  x2 = snapshots[:, 1:]
  u, s, vh = np.linalg.svd(x1, full_matrices=False)
  if rank is None:
    rank = min(u.shape[1], vh.shape[0])
  rank = max(1, min(rank, u.shape[1], vh.shape[0]))
  u = u[:, :rank]
  s = s[:rank]
  vh = vh[:rank, :]
  s_inv = np.where(s > 0, 1.0 / s, 0.0)
  atilde = (u.T @ x2 @ vh.T) * s_inv[None, :]
  eigenvalues, eigenvectors = np.linalg.eig(atilde)
  modes = (x2 @ vh.T) * s_inv[None, :] @ eigenvectors
  amplitudes = np.linalg.pinv(modes) @ x1[:, 0]
  return DMDResult(
      eigenvalues=eigenvalues,
      modes=modes,
      amplitudes=amplitudes,
      rank=rank,
      singular_values=s,
  )


def hankel_dmd(
    series: np.ndarray,
    dimension: int | None = None,
    delay: int | None = None,
    rank: int | None = None,
) -> 'DMDResult':
  """DMD on the Hankel matrix of a scalar series.

  Args:
    series: 1-D array of shape ``(n,)``.
    dimension: Embedding dimension; if ``None`` it is chosen by FNN.
    delay: Delay in samples; if ``None`` it is chosen by the AMI.
    rank: Truncation rank for DMD.

  Returns:
    A :class:`DMDResult` whose eigenvalues are the discrete-time Koopman
    eigenvalues of the reconstructed dynamics.
  """
  series = np.asarray(series, dtype=np.float64).ravel()
  if dimension is None:
    dimension = delay_lib.estimate_dimension(
        series, delay=delay if delay is not None else 1
    )
  if delay is None:
    delay = delay_lib.estimate_delay(series)
  matrix = delay_lib.hankel(series, dimension, delay)
  return dmd(matrix, rank=rank)


def koopman_operator(snapshots: np.ndarray) -> np.ndarray:
  """Least-squares Koopman operator ``A`` with ``x2 ~ A x1``.

  Args:
    snapshots: 2-D array of shape ``(dim, steps)``.

  Returns:
    The ``(dim, dim)`` operator ``x2 @ pinv(x1)``.
  """
  snapshots = np.asarray(snapshots, dtype=np.float64)
  x1 = snapshots[:, :-1]
  x2 = snapshots[:, 1:]
  return x2 @ np.linalg.pinv(x1)


@dataclasses.dataclass(frozen=True)
class DMDResult:
  """Eigen-decomposition of a reduced Koopman operator.

  Attributes:
    eigenvalues: Complex discrete-time eigenvalues ``mu``.
    modes: DMD modes, one column per eigenvalue.
    amplitudes: Projection of the initial condition onto the modes.
    rank: Truncation rank used.
    singular_values: Retained singular values of ``X1``.
  """

  eigenvalues: np.ndarray
  modes: np.ndarray
  amplitudes: np.ndarray
  rank: int
  singular_values: np.ndarray

  def frequencies(self, dt: float = 1.0) -> np.ndarray:
    """Continuous frequencies ``angle(mu) / (2 pi dt)`` in cycles per unit time.

    Args:
      dt: Sampling interval.

    Returns:
      Array of frequencies, one per eigenvalue.
    """
    return np.angle(self.eigenvalues) / (2.0 * np.pi * dt)

  def growth_rates(self, dt: float = 1.0) -> np.ndarray:
    """Continuous growth rates ``log|mu| / dt``.

    Zero is neutral, negative is decaying, positive is growing.

    Args:
      dt: Sampling interval.

    Returns:
      Array of growth rates, one per eigenvalue.
    """
    with np.errstate(divide='ignore'):
      return np.log(np.abs(self.eigenvalues)) / dt

  def stable_mask(self, tolerance: float = 0.05) -> np.ndarray:
    """Boolean mask of eigenvalues whose modulus is within ``tolerance`` of 1.

    Args:
      tolerance: Half-width of the unit-circle band.

    Returns:
      Boolean array, one entry per eigenvalue.
    """
    return np.abs(np.abs(self.eigenvalues) - 1.0) <= tolerance

  def dominant_frequency(self, dt: float = 1.0) -> float:
    """Frequency of the mode with the largest amplitude magnitude.

    Args:
      dt: Sampling interval.

    Returns:
      Frequency in cycles per unit time (non-negative).
    """
    weight = np.abs(self.amplitudes)
    if not np.any(weight > 0):
      return 0.0
    index = int(np.argmax(weight))
    return float(abs(self.frequencies(dt)[index]))
