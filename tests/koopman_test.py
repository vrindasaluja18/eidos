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
"""Tests for the Koopman (DMD) module."""

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from eidos import koopman


class DmdTest(absltest.TestCase):

  def test_recovers_a_known_linear_operator(self):
    rng = np.random.default_rng(0)
    operator = np.array([[0.9, 0.0], [0.0, 1.05]])
    state = rng.normal(size=(2, 200))
    snapshots = np.empty_like(state)
    snapshots[:, 0] = state[:, 0]
    for t in range(1, state.shape[1]):
      snapshots[:, t] = operator @ snapshots[:, t - 1]
    result = koopman.dmd(snapshots, rank=2)
    recovered = koopman.koopman_operator(snapshots)
    np.testing.assert_allclose(recovered, operator, atol=1e-6)
    np.testing.assert_allclose(
        np.sort(np.abs(result.eigenvalues)), np.array([0.9, 1.05]), atol=1e-6
    )

  def test_rank_is_capped(self):
    rng = np.random.default_rng(1)
    snapshots = rng.normal(size=(20, 100))
    result = koopman.dmd(snapshots, rank=5)
    self.assertEqual(result.rank, 5)
    self.assertEqual(result.modes.shape[1], 5)

  def test_requires_two_snapshots(self):
    with self.assertRaises(ValueError):
      koopman.dmd(np.zeros((3, 1)))


class HankelDmdTest(parameterized.TestCase):

  @parameterized.parameters(0.05, 0.1, 0.2)
  def test_recovers_sinusoid_frequency(self, frequency):
    steps = np.arange(3000)
    series = np.sin(2.0 * np.pi * frequency * steps)
    result = koopman.hankel_dmd(series, dimension=8, delay=1)
    self.assertAlmostEqual(
        result.dominant_frequency(), frequency, places=3
    )

  def test_koopman_modes_of_sinusoid_are_on_unit_circle(self):
    steps = np.arange(3000)
    series = np.sin(2.0 * np.pi * 0.07 * steps)
    result = koopman.hankel_dmd(series, dimension=6, delay=1)
    amplitudes = np.abs(result.amplitudes)
    strongest = np.argsort(amplitudes)[-2:]
    self.assertTrue(np.all(result.stable_mask()[strongest]))

  def test_growth_rates_of_expanding_signal_are_positive(self):
    steps = np.arange(200)
    series = 1.05**steps
    result = koopman.dmd(series[None, :], rank=1)
    self.assertGreater(float(result.growth_rates()[0]), 0.0)


if __name__ == '__main__':
  absltest.main()
