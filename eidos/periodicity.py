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
"""Periodicity from the tail of the autocorrelation.

A bounded chaotic signal and a clean cycle both give Koopman modes of modulus
one over a short window, so the spectrum alone cannot tell them apart. The
honest separator is how the autocorrelation decays over *long* lags. A signal
supported on a finite set of frequencies is almost periodic: its
autocorrelation does not decay. A mixing chaotic or noisy signal has an
autocorrelation that decays to zero. This is the dichotomy between a
zero-entropy (periodic / quasi-periodic) process and a positive-entropy one,
read directly off the data.

The statistic here is the mean absolute autocorrelation over the second
quarter of the lags, a lag range long enough that any genuine mixing has
already happened but short enough to keep enough samples. It is
O(n log n) via FFT and needs no parameters beyond the range.
"""

import numpy as np


def autocorrelation(series: np.ndarray, max_lag: int) -> np.ndarray:
  """Biased sample autocorrelation of a series up to ``max_lag``.

  Args:
    series: 1-D array of shape ``(n,)``.
    max_lag: Largest lag to return.

  Returns:
    Array of shape ``(max_lag + 1,)`` with ``acf[0] == 1``.

  Raises:
    ValueError: If the series is constant or too short.
  """
  series = np.asarray(series, dtype=np.float64).ravel()
  if series.size < 4:
    raise ValueError(f'series of length {series.size} is too short for ACF.')
  centred = series - series.mean()
  if not np.any(centred):
    raise ValueError('series is constant; autocorrelation is undefined.')
  max_lag = int(min(max_lag, series.size - 1))
  spectrum = np.fft.rfft(centred, 2 * series.size)
  power = spectrum * np.conj(spectrum)
  acf = np.fft.irfft(power)[: max_lag + 1]
  return acf / acf[0]


def long_range_coherence(series: np.ndarray) -> float:
  """Mean absolute autocorrelation over the second quarter of the lags.

  Near 1 means the signal is periodic or quasi-periodic (no long-run
  mixing); near 0 means it mixes, as chaos and noise do.

  Args:
    series: 1-D array of shape ``(n,)``.

  Returns:
    A value in ``[0, 1]``.
  """
  series = np.asarray(series, dtype=np.float64).ravel()
  acf = autocorrelation(series, max_lag=series.size // 2)
  lo = series.size // 4
  hi = series.size // 2
  if hi <= lo:
    return 0.0
  return float(np.mean(np.abs(acf[lo:hi])))


def is_periodic(series: np.ndarray, threshold: float = 0.15) -> bool:
  """Classifies a series as periodic/quasi-periodic versus mixing.

  Args:
    series: 1-D array of shape ``(n,)``.
    threshold: Value of :func:`long_range_coherence` above which the series is
      called periodic.

  Returns:
    ``True`` if the long-range coherence exceeds ``threshold``.
  """
  return long_range_coherence(series) > threshold
