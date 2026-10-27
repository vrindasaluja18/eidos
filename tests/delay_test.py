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
"""Tests for the delay embedding module."""

from absl.testing import absltest
import numpy as np

from eidos import delay


def _lorenz63(num_steps: int = 6000, dt: float = 0.01) -> np.ndarray:
  """Integrates the Lorenz-63 system and returns the x-coordinate."""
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


class EmbedTest(absltest.TestCase):

  def test_matches_manual_construction(self):
    series = np.arange(10.0)
    embedded = delay.embed(series, dimension=3, delay=2)
    expected = np.array([
        [0.0, 2.0, 4.0],
        [1.0, 3.0, 5.0],
        [2.0, 4.0, 6.0],
        [3.0, 5.0, 7.0],
        [4.0, 6.0, 8.0],
        [5.0, 7.0, 9.0],
    ])
    np.testing.assert_allclose(embedded, expected)

  def test_hankel_is_transpose(self):
    series = np.sin(np.linspace(0.0, 10.0, 50))
    np.testing.assert_allclose(
        delay.hankel(series, 4, 3), delay.embed(series, 4, 3).T
    )

  def test_rejects_short_series(self):
    with self.assertRaises(ValueError):
      delay.embed(np.arange(3.0), dimension=4, delay=1)

  def test_rejects_bad_parameters(self):
    series = np.arange(20.0)
    with self.assertRaises(ValueError):
      delay.embed(series, dimension=0, delay=1)
    with self.assertRaises(ValueError):
      delay.embed(series, dimension=2, delay=0)


class MutualInformationTest(absltest.TestCase):

  def test_first_lag_is_most_informative(self):
    rng = np.random.default_rng(0)
    series = rng.normal(size=4000)
    ami = delay.average_mutual_information(series, max_delay=10)
    self.assertGreater(ami[0], ami[-1])

  def test_sinusoid_delay_is_within_a_quarter_period(self):
    period = 50
    series = np.sin(2.0 * np.pi * np.arange(4000) / period)
    estimated = delay.estimate_delay(series, max_delay=60)
    self.assertGreaterEqual(estimated, 1)
    self.assertLessEqual(estimated, period // 2)


class FalseNearestNeighboursTest(absltest.TestCase):

  def test_fraction_falls_with_dimension_on_lorenz(self):
    series = _lorenz63()
    choice = delay.choose_embedding(series, max_dimension=8, max_delay=40)
    self.assertLess(choice.false_neighbours[-1], 0.05)
    self.assertGreater(choice.false_neighbours[0], 0.5)

  def test_dimension_is_small_and_positive(self):
    series = _lorenz63()
    dimension = delay.estimate_dimension(series, max_dimension=8)
    self.assertGreaterEqual(dimension, 2)
    self.assertLessEqual(dimension, 5)


class TakensBoundTest(absltest.TestCase):

  def test_bound_is_strictly_above_twice_the_dimension(self):
    self.assertEqual(delay.takens_dimension_bound(0.0), 1)
    self.assertEqual(delay.takens_dimension_bound(2.06), 5)
    self.assertEqual(delay.takens_dimension_bound(3.0), 7)

  def test_negative_dimension_rejected(self):
    with self.assertRaises(ValueError):
      delay.takens_dimension_bound(-1.0)


if __name__ == '__main__':
  absltest.main()
