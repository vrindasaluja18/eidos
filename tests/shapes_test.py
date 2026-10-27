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
"""Tests for the shapes report and model-class recommendation."""

import dataclasses

from absl.testing import absltest
import numpy as np

from eidos import shapes


def _lorenz63(num_steps: int = 8000, dt: float = 0.01) -> np.ndarray:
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


def _synthetic_report(**overrides) -> shapes.ShapeReport:
  """A report with neutral defaults, for testing the recommendation rules."""
  base = shapes.ShapeReport(
      length=8000,
      delay=1,
      embedding_dimension=3,
      takens_bound=5,
      false_neighbours=np.array([1.0, 0.0, 0.0]),
      mutual_information=np.zeros(10),
      effective_rank=5,
      participation_ratio=3.0,
      memory_order=3,
      state_dimension=5,
      top_correlation=np.array([0.9, 0.9, 0.9]),
      permutation_pvalue=np.array([0.01, 0.01, 0.01]),
      hankel_depth=60,
      long_range_coherence=0.01,
      betti_1_persistent=False,
      betti_1_radii=(0.0, 0.0),
      dominant_frequency=0.0,
      periodic_fraction=0.0,
  )
  return dataclasses.replace(base, **overrides)


class RecommendTest(absltest.TestCase):

  def test_no_memory_when_present_does_not_predict(self):
    report = _synthetic_report(permutation_pvalue=np.array([0.4, 0.5, 0.6]))
    self.assertEqual(
        shapes.recommend(report).model_class, shapes.MEMORYLESS
    )

  def test_cycle_when_signal_does_not_mix(self):
    report = _synthetic_report(long_range_coherence=0.4)
    self.assertEqual(
        shapes.recommend(report).model_class, shapes.LATENT_STATE
    )

  def test_delay_window_when_memory_is_short(self):
    report = _synthetic_report(memory_order=1, state_dimension=2)
    self.assertEqual(
        shapes.recommend(report).model_class, shapes.DELAY_WINDOW
    )

  def test_reservoir_when_memory_is_long(self):
    report = _synthetic_report(memory_order=6, state_dimension=9)
    self.assertEqual(
        shapes.recommend(report).model_class, shapes.RESERVOIR
    )

  def test_every_recommendation_has_reasons(self):
    report = _synthetic_report()
    self.assertTrue(shapes.recommend(report).reasons)


class AnalyseTest(absltest.TestCase):

  def test_iid_noise_is_memoryless(self):
    rng = np.random.default_rng(0)
    report, recommendation = shapes.analyse_observations(
        rng.normal(size=(4000, 1)), n_permutations=80, betti_steps=16
    )
    self.assertEqual(recommendation.model_class, shapes.MEMORYLESS)
    self.assertGreater(report.permutation_pvalue.min(), 0.05)

  def test_sinusoid_is_a_cycle(self):
    steps = np.arange(8000)
    series = np.sin(2.0 * np.pi * 0.02 * steps)
    report, recommendation = shapes.analyse_observations(
        series[:, None], n_permutations=80, betti_steps=20
    )
    self.assertEqual(recommendation.model_class, shapes.LATENT_STATE)
    self.assertGreater(report.long_range_coherence, 0.15)
    self.assertAlmostEqual(report.dominant_frequency, 0.02, places=3)

  def test_lorenz_is_not_reported_as_a_clean_cycle(self):
    report, recommendation = shapes.analyse_observations(
        _lorenz63()[:, None], n_permutations=80, betti_steps=16
    )
    self.assertLess(report.long_range_coherence, 0.15)
    self.assertNotEqual(recommendation.model_class, shapes.LATENT_STATE)

  def test_report_round_trips_to_dict(self):
    rng = np.random.default_rng(1)
    report = shapes.analyse(
        rng.normal(size=3000), n_permutations=40, betti_steps=12
    )
    summary = report.as_dict()
    self.assertIn('effective_rank', summary)
    self.assertIn('long_range_coherence', summary)
    self.assertIsInstance(summary['top_correlation'], list)

  def test_rejects_bad_observations(self):
    with self.assertRaises(ValueError):
      shapes.analyse_observations(np.zeros((1, 5)))


if __name__ == '__main__':
  absltest.main()
