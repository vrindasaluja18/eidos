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
"""Tests for the topology module."""

from absl.testing import absltest
import numpy as np

from eidos import topology


class Gf2RankTest(absltest.TestCase):

  def test_identity_columns_are_independent(self):
    columns = [0b1, 0b10, 0b100]
    self.assertEqual(topology.gf2_rank(columns), 3)

  def test_duplicate_column_is_dependent(self):
    self.assertEqual(topology.gf2_rank([0b11, 0b11]), 1)

  def test_xor_dependency(self):
    self.assertEqual(topology.gf2_rank([0b01, 0b10, 0b11]), 2)

  def test_empty_is_zero(self):
    self.assertEqual(topology.gf2_rank([]), 0)


class VietorisRipsTest(absltest.TestCase):

  def test_triangle_is_connected_and_loopless(self):
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.9]])
    beta_0, beta_1 = topology.vietoris_rips_betti(points, eps=2.0)
    self.assertEqual(beta_0, 1)
    self.assertEqual(beta_1, 0)

  def test_four_points_in_a_ring_has_one_loop(self):
    points = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    # Radius large enough for the ring edges but not the diagonals.
    beta_0, beta_1 = topology.vietoris_rips_betti(points, eps=1.5)
    self.assertEqual(beta_0, 1)
    self.assertEqual(beta_1, 1)

  def test_disconnected_points_have_many_components(self):
    points = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    beta_0, beta_1 = topology.vietoris_rips_betti(points, eps=0.5)
    self.assertEqual(beta_0, 3)
    self.assertEqual(beta_1, 0)


class BettiCurveTest(absltest.TestCase):

  def test_circle_has_a_persistent_loop(self):
    rng = np.random.default_rng(0)
    angles = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    circle = np.c_[np.cos(angles), np.sin(angles)]
    circle = circle + 0.03 * rng.normal(size=circle.shape)
    curve = topology.betti_curve(circle, n_steps=30)
    count, low, high = curve.persistent_beta_1(min_run=5)
    self.assertEqual(count, 1)
    self.assertGreater(high, low)

  def test_gaussian_blob_has_no_persistent_loop(self):
    rng = np.random.default_rng(1)
    blob = rng.normal(size=(120, 2))
    curve = topology.betti_curve(blob, n_steps=30)
    count, _, _ = curve.persistent_beta_1(min_run=5)
    self.assertEqual(count, 0)

  def test_too_few_points_rejected(self):
    with self.assertRaises(ValueError):
      topology.betti_curve(np.zeros((2, 2)))


if __name__ == '__main__':
  absltest.main()
