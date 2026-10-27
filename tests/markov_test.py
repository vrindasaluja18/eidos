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
"""Tests for the markov (memory) module."""

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from eidos import markov


class CanonicalCorrelationTest(absltest.TestCase):

  def test_perfectly_correlated_inputs(self):
    rng = np.random.default_rng(0)
    signal = rng.normal(size=(1, 500))
    correlations = markov.canonical_correlations(signal, signal.copy())
    np.testing.assert_allclose(correlations, [1.0], atol=1e-6)

  def test_independent_inputs_are_small(self):
    rng = np.random.default_rng(1)
    left = rng.normal(size=(3, 2000))
    right = rng.normal(size=(3, 2000))
    correlations = markov.canonical_correlations(left, right)
    self.assertLess(correlations.max(), 0.15)

  def test_shape_mismatch_rejected(self):
    with self.assertRaises(ValueError):
      markov.canonical_correlations(np.zeros((2, 10)), np.zeros((2, 9)))


class BartlettTest(absltest.TestCase):

  def test_strong_correlations_are_significant(self):
    correlations = np.array([0.9, 0.8, 0.02, 0.01])
    self.assertEqual(
        markov.bartlett_significant_count(correlations, n=1000), 2
    )

  def test_all_small_correlations_are_insignificant(self):
    correlations = np.array([0.01, 0.005, 0.002])
    self.assertEqual(
        markov.bartlett_significant_count(correlations, n=1000), 0
    )


class BlockPermutationTest(absltest.TestCase):

  def test_dependent_series_gives_small_pvalue(self):
    rng = np.random.default_rng(0)
    num_steps = 2000
    series = np.zeros(num_steps)
    for t in range(1, num_steps):
      series[t] = 0.9 * series[t - 1] + rng.normal()
    past = series[:-1][None, :]
    future = series[1:][None, :]
    p_value = markov.block_permutation_pvalue(
        past, future, n_permutations=200, block_size=20, seed=0
    )
    self.assertLess(p_value, 0.05)

  def test_independent_series_gives_large_pvalue(self):
    rng = np.random.default_rng(1)
    past = rng.normal(size=(1, 2000))
    future = rng.normal(size=(1, 2000))
    p_value = markov.block_permutation_pvalue(
        past, future, n_permutations=200, block_size=20, seed=0
    )
    self.assertGreater(p_value, 0.05)

  def test_unknown_statistic_rejected(self):
    with self.assertRaises(ValueError):
      markov.block_permutation_pvalue(
          np.zeros((1, 10)), np.zeros((1, 10)), statistic='nope'
      )


class MemoryReportTest(parameterized.TestCase):

  def test_ar1_is_first_order(self):
    rng = np.random.default_rng(0)
    num_steps = 4000
    series = np.zeros(num_steps)
    for t in range(1, num_steps):
      series[t] = 0.8 * series[t - 1] + rng.normal()
    report = markov.memory_report(
        series, max_past=6, n_permutations=100, seed=0
    )
    self.assertEqual(report.order, 1)
    self.assertEqual(report.state_dimension, 1)

  def test_iid_is_not_predictable(self):
    rng = np.random.default_rng(1)
    report = markov.memory_report(
        rng.normal(size=4000), max_past=6, n_permutations=100, seed=0
    )
    self.assertGreater(report.permutation_pvalue.min(), 0.05)

  def test_sufficient_order_uses_the_plateau(self):
    top = np.array([0.5, 0.8, 0.805, 0.806])
    p_values = np.array([0.001, 0.001, 0.001, 0.001])
    self.assertEqual(markov.sufficient_order(top, p_values), 2)


if __name__ == '__main__':
  absltest.main()
