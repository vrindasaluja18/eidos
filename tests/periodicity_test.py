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
"""Tests for the periodicity module."""

from absl.testing import absltest
import numpy as np

from eidos import periodicity


def _lorenz63(num_steps: int = 12000, dt: float = 0.01) -> np.ndarray:
  state = np.array([1.0, 1.0, 1.0])
  trajectory = []
  for _ in range(num_steps):
    derivative = np.array([
        10.0 * (state[1] - state[0]),
        state[0] * (28.0 - state[2]) - state[1],
        state[0] * state[1] - 8.0 / 3.0 * state[2],
    ])
    state = state + dt * derivative
    trajectory.append(state[0])
  return np.array(trajectory)


class AutocorrelationTest(absltest.TestCase):

  def test_first_lag_is_one(self):
    rng = np.random.default_rng(0)
    acf = periodicity.autocorrelation(rng.normal(size=500), max_lag=20)
    self.assertAlmostEqual(acf[0], 1.0, places=6)

  def test_constant_series_rejected(self):
    with self.assertRaises(ValueError):
      periodicity.autocorrelation(np.ones(100), max_lag=10)


class LongRangeCoherenceTest(absltest.TestCase):

  def test_sinusoid_is_coherent(self):
    steps = np.arange(8000)
    series = np.sin(2.0 * np.pi * 0.02 * steps)
    self.assertGreater(periodicity.long_range_coherence(series), 0.15)
    self.assertTrue(periodicity.is_periodic(series))

  def test_white_noise_is_not_coherent(self):
    rng = np.random.default_rng(0)
    self.assertLess(
        periodicity.long_range_coherence(rng.normal(size=8000)), 0.15
    )

  def test_chaos_is_not_coherent(self):
    self.assertLess(
        periodicity.long_range_coherence(_lorenz63()), 0.15
    )

  def test_ar1_is_not_coherent(self):
    rng = np.random.default_rng(1)
    num_steps = 8000
    series = np.zeros(num_steps)
    for t in range(1, num_steps):
      series[t] = 0.8 * series[t - 1] + rng.normal()
    self.assertFalse(periodicity.is_periodic(series))


if __name__ == '__main__':
  absltest.main()
