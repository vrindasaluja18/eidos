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
"""Effective rank of a data matrix, with the noise floor made explicit.

If a matrix has ``r`` signal directions plus white noise, its singular value
spectrum is ``r`` large values followed by a Marchenko-Pastur bulk. The naive
move is to eyeball the gap. That is a guess. Gavish & Donoho (2014) give the
threshold that is asymptotically minimax-optimal for this problem, and a
noise level estimated from the median singular value rather than from the
tail. Both are computed here from first principles; the aspect-ratio
correction is a numeric median of the Marchenko-Pastur law, not a magic
constant, and the ``beta = 1`` case reproduces the paper's ``4 / sqrt(3)``.

Everything is dense linear algebra on a single CPU. A Hankel matrix of a few
thousand samples by a few tens of lags is at most a few MB.
"""

import dataclasses

import numpy as np


def marchenko_pastur_density(
    x: np.ndarray, beta: float
) -> np.ndarray:
  """Marchenko-Pastur density of the sample covariance eigenvalues.

  Args:
    x: Points at which to evaluate the density.
    beta: Aspect ratio ``min(n, p) / max(n, p)`` in ``(0, 1]``.

  Returns:
    Density values, zero outside the support
    ``[(1 - sqrt(beta))^2, (1 + sqrt(beta))^2]``.
  """
  if not 0 < beta <= 1:
    raise ValueError(f'beta must be in (0, 1], got {beta}.')
  x = np.asarray(x, dtype=np.float64)
  lower = (1.0 - np.sqrt(beta)) ** 2
  upper = (1.0 + np.sqrt(beta)) ** 2
  inside = (x > lower) & (x < upper)
  density = np.zeros_like(x)
  safe = np.where(inside, x, 1.0)
  density[inside] = np.sqrt((upper - safe[inside]) * (safe[inside] - lower))
  density[inside] /= 2.0 * np.pi * beta * safe[inside]
  return density


def marchenko_pastur_median(beta: float, points: int = 4001) -> float:
  """Median of the Marchenko-Pastur law for aspect ratio ``beta``.

  The density has an integrable ``1/sqrt(t - beta_minus)`` singularity at the
  lower edge, so the CDF is integrated in the substituted variable
  ``t = beta_minus + (beta_plus - beta_minus) * u^2`` which removes it.

  Args:
    beta: Aspect ratio ``min(n, p) / max(n, p)`` in ``(0, 1]``.
    points: Number of quadrature points.

  Returns:
    The value ``m`` with ``integral_0^m density = 1/2``.
  """
  if not 0 < beta <= 1:
    raise ValueError(f'beta must be in (0, 1], got {beta}.')
  lower = (1.0 - np.sqrt(beta)) ** 2
  upper = (1.0 + np.sqrt(beta)) ** 2
  width = upper - lower
  u = np.linspace(0.0, 1.0, points)
  t = lower + width * u**2
  # density(t) * dt/du, with the singular factor cancelled analytically.
  with np.errstate(divide='ignore', invalid='ignore'):
    integrand = width**2 * u**2 * np.sqrt(np.clip(1.0 - u**2, 0.0, None))
    integrand = integrand / (np.pi * beta * np.where(t > 0, t, np.inf))
  integrand[~np.isfinite(integrand)] = 0.0
  cdf = np.cumsum(integrand)
  cdf /= cdf[-1]
  return float(np.interp(0.5, cdf, t))


def gavish_donoho_lambda(beta: float) -> float:
  """Returns ``lambda(beta)``, the threshold in units of ``sigma*sqrt(n)``.

  This is the closed form derived in Gavish & Donoho (2014):

  ``lambda(beta) = sqrt(2(beta + 1) + 8 beta / (beta + 1 +
  sqrt(beta^2 + 14 beta + 1)))``.

  For ``beta = 1`` it is exactly ``4 / sqrt(3)``.

  Args:
    beta: Aspect ratio ``min(n, p) / max(n, p)`` in ``(0, 1]``.

  Returns:
    The threshold multiplier.
  """
  if not 0 < beta <= 1:
    raise ValueError(f'beta must be in (0, 1], got {beta}.')
  return float(
      np.sqrt(
          2.0 * (beta + 1.0)
          + 8.0 * beta / (beta + 1.0 + np.sqrt(beta * beta + 14.0 * beta + 1.0))
      )
  )


def gavish_donoho_omega(beta: float) -> float:
  """Returns ``omega(beta) = lambda(beta) / sqrt(mu_beta)``.

  ``mu_beta`` is the median of the Marchenko-Pastur distribution, so the
  optimal hard threshold is ``omega(beta)`` times the median singular value of
  the data matrix. The paper tabulates ``omega(1) = 2.8582`` and
  ``omega(0.05) = 1.5194``; this implementation reproduces Table IV.

  Args:
    beta: Aspect ratio ``min(n, p) / max(n, p)`` in ``(0, 1]``.

  Returns:
    The dimensionless multiplier.
  """
  if not 0 < beta <= 1:
    raise ValueError(f'beta must be in (0, 1], got {beta}.')
  return gavish_donoho_lambda(beta) / np.sqrt(marchenko_pastur_median(beta))


def effective_rank(
    matrix: np.ndarray,
    beta: float | None = None,
    kind: str = 'gavish_donoho',
) -> int:
  """Counts singular values above the Marchenko-Pastur noise floor.

  Args:
    matrix: 2-D array of shape ``(n, p)``.
    beta: Aspect ratio; if ``None`` it is inferred from the shape.
    kind: ``'gavish_donoho'`` uses the optimal hard threshold scaled by the
      robust median noise estimate. ``'raw'`` counts strictly positive
      singular values (no noise model).

  Returns:
    The number of signal directions, in ``[0, min(n, p)]``.

  Raises:
    ValueError: If ``matrix`` is not 2-D or ``kind`` is unknown.
  """
  matrix = np.asarray(matrix, dtype=np.float64)
  if matrix.ndim != 2:
    raise ValueError(f'matrix must be 2-D, got shape {matrix.shape}.')
  singular = np.linalg.svd(matrix, compute_uv=False)
  if kind == 'raw':
    return int(np.sum(singular > 0.0))
  if kind != 'gavish_donoho':
    raise ValueError(f'unknown kind {kind!r}.')
  n, p = matrix.shape
  if beta is None:
    beta = min(n, p) / max(n, p)
  # sigma_hat = median(singular) / (sqrt(max(n, p)) * mu); the paper's
  # threshold omega * sigma_hat * sqrt(max(n, p)) simplifies to omega times
  # the median singular value, since omega = lambda / mu. On a noiseless
  # matrix the median is at the numerical floor, so a precision guard is also
  # applied; the larger of the two wins.
  threshold = gavish_donoho_omega(beta) * float(np.median(singular))
  precision_floor = (
      singular[0] * max(n, p) * float(np.finfo(np.float64).eps)
  )
  threshold = max(threshold, precision_floor)
  return int(np.sum(singular > threshold))


def participation_ratio(matrix: np.ndarray) -> float:
  """Participation ratio ``(sum s^2)^2 / sum s^4`` of the singular values.

  A continuous stand-in for the rank: one direction gives 1, ``k`` equal
  directions give ``k``.

  Args:
    matrix: 2-D array of shape ``(n, p)``.

  Returns:
    The participation ratio, at least 0.
  """
  singular = np.linalg.svd(np.asarray(matrix, np.float64), compute_uv=False)
  s2 = singular**2
  total = s2.sum()
  if total <= 0:
    return 0.0
  return float(total**2 / np.sum(s2**2))


def spectrum_summary(matrix: np.ndarray) -> 'SpectrumSummary':
  """Computes the full spectrum summary of a data matrix.

  Args:
    matrix: 2-D array of shape ``(n, p)``.

  Returns:
    A :class:`SpectrumSummary`.
  """
  matrix = np.asarray(matrix, dtype=np.float64)
  n, p = matrix.shape
  beta = min(n, p) / max(n, p)
  singular = np.linalg.svd(matrix, compute_uv=False)
  return SpectrumSummary(
      singular_values=singular,
      beta=beta,
      omega=gavish_donoho_omega(beta),
      effective_rank=effective_rank(matrix, beta=beta),
      participation_ratio=participation_ratio(matrix),
  )


@dataclasses.dataclass(frozen=True)
class SpectrumSummary:
  """Singular value summary of a data matrix.

  Attributes:
    singular_values: Singular values in descending order.
    beta: Aspect ratio ``min(n, p) / max(n, p)``.
    omega: Gavish-Donoho noise multiplier ``omega(beta)``.
    effective_rank: Number of singular values above the noise floor.
    participation_ratio: Continuous rank estimate.
  """

  singular_values: np.ndarray
  beta: float
  omega: float
  effective_rank: int
  participation_ratio: float
