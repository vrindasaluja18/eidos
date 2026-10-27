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
"""Tests for the spectrum module."""

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from eidos import spectrum


class MarchenkoPasturTest(absltest.TestCase):

  def test_density_integrates_to_one(self):
    grid = np.linspace(1e-6, 4.0, 400001)
    density = spectrum.marchenko_pastur_density(grid, beta=1.0)
    mass = np.trapezoid(density, grid)
    self.assertAlmostEqual(mass, 1.0, places=2)

  def test_median_at_full_rank(self):
    # The Marchenko-Pastur law at beta = 1 has median 0.6528, the value that
    # makes omega(1) = 2.8582 in Gavish & Donoho's Table IV. (It is not the
    # symmetric Wigner semicircle, which would put the median at 1.0.)
    self.assertAlmostEqual(
        spectrum.marchenko_pastur_median(1.0), 0.6528, places=2
    )


class GavishDonohoTest(parameterized.TestCase):

  @parameterized.parameters(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
  def test_omega_matches_table_four(self, beta):
    expected = {
        0.05: 1.5194,
        0.1: 1.6089,
        0.25: 1.8371,
        0.5: 2.1711,
        0.75: 2.5011,
        0.9: 2.7099,
        1.0: 2.8582,
    }
    self.assertAlmostEqual(
        spectrum.gavish_donoho_omega(beta), expected[beta], places=2
    )

  def test_lambda_at_full_rank_is_four_over_sqrt_three(self):
    self.assertAlmostEqual(
        spectrum.gavish_donoho_lambda(1.0), 4.0 / np.sqrt(3.0), places=6
    )

  def test_beta_out_of_range_rejected(self):
    with self.assertRaises(ValueError):
      spectrum.gavish_donoho_omega(0.0)
    with self.assertRaises(ValueError):
      spectrum.gavish_donoho_omega(1.5)


class EffectiveRankTest(parameterized.TestCase):

  @parameterized.parameters(3, 6)
  def test_recovers_signal_rank_plus_noise(self, rank):
    rng = np.random.default_rng(0)
    num_rows, num_cols = 360, 2000
    left = rng.normal(size=(num_rows, rank))
    right = rng.normal(size=(rank, num_cols))
    signal = left @ np.diag(np.linspace(9.0, 5.0, rank)) @ right
    noise = rng.normal(size=(num_rows, num_cols)) * 0.5
    self.assertEqual(
        spectrum.effective_rank(signal + noise), rank
    )

  def test_pure_noise_gives_zero(self):
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(100, 4000))
    self.assertEqual(spectrum.effective_rank(noise), 0)

  def test_noiseless_signal_is_exact(self):
    rng = np.random.default_rng(2)
    left = rng.normal(size=(50, 3))
    right = rng.normal(size=(3, 400))
    matrix = left @ right
    self.assertEqual(spectrum.effective_rank(matrix), 3)

  def test_participation_ratio_of_equal_singular_values(self):
    matrix = np.eye(5)
    self.assertAlmostEqual(spectrum.participation_ratio(matrix), 5.0)

  def test_rank_never_exceeds_dimensions(self):
    rng = np.random.default_rng(3)
    matrix = rng.normal(size=(4, 300))
    self.assertLessEqual(spectrum.effective_rank(matrix), 4)


class SpectrumSummaryTest(absltest.TestCase):

  def test_summary_fields_are_consistent(self):
    rng = np.random.default_rng(4)
    matrix = rng.normal(size=(30, 500))
    summary = spectrum.spectrum_summary(matrix)
    self.assertEqual(summary.singular_values.shape, (30,))
    self.assertAlmostEqual(summary.beta, 30.0 / 500.0)
    self.assertGreater(summary.omega, 0.0)
    self.assertEqual(summary.effective_rank, 0)


if __name__ == '__main__':
  absltest.main()
