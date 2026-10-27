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
"""Tests for the substrate rollout adapter."""

from absl.testing import absltest
import numpy as np

from eidos import rollout


class FrameFeaturesTest(absltest.TestCase):

  def test_pooling_averages_each_cell(self):
    frame = np.zeros((4, 4, 3))
    frame[:2, :2, 0] = 1.0
    features = rollout.frame_features(frame, grid=2)
    self.assertEqual(features.shape, (2 * 2 * 3,))
    self.assertAlmostEqual(features[0], 1.0)
    self.assertAlmostEqual(features[1], 0.0)

  def test_rejects_indivisible_grid(self):
    with self.assertRaises(ValueError):
      rollout.frame_features(np.zeros((5, 5, 3)), grid=2)

  def test_rejects_non_image(self):
    with self.assertRaises(ValueError):
      rollout.frame_features(np.zeros((4, 4)), grid=2)


class ObservationVectorTest(absltest.TestCase):

  def test_concatenates_rgb_and_scalars(self):
    observation = {
        'RGB': np.zeros((4, 4, 3)),
        'COLLECTIVE_REWARD': np.array(2.0),
    }
    vector = rollout.observation_vector(
        observation, grid=2, keys=('RGB', 'COLLECTIVE_REWARD')
    )
    self.assertEqual(vector.shape, (2 * 2 * 3 + 1,))
    self.assertAlmostEqual(vector[-1], 2.0)

  def test_missing_key_rejected(self):
    with self.assertRaises(KeyError):
      rollout.observation_vector({'RGB': np.zeros((4, 4, 3))}, keys=('NOPE',))


class RandomPolicyTest(absltest.TestCase):

  def test_actions_are_within_bounds(self):
    class _Spec:
      num_values = 4

    policy = rollout.random_policy([_Spec()], seed=0)
    actions = [policy() for _ in range(100)]
    self.assertTrue(all(0 <= action < 4 for action in actions))


class CollectRolloutTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    try:
      import meltingpot  # pylint: disable=g-import-not-at-top,unused-import
    except ImportError:
      self.skipTest('meltingpot is not installed; skipping substrate test.')

  def test_collects_a_finite_stream_from_a_real_substrate(self):
    # This builds a real Melting Pot substrate and steps it on the CPU.
    result = rollout.collect_rollout(
        'coop_mining', num_steps=8, grid=4, seed=0
    )
    self.assertEqual(result.observations.shape[0], 8)
    self.assertEqual(result.observations.shape[1], 4 * 4 * 3)
    self.assertTrue(np.all(np.isfinite(result.observations)))

  def test_rejects_non_positive_steps(self):
    with self.assertRaises(ValueError):
      rollout.collect_rollout('coop_mining', num_steps=0)


if __name__ == '__main__':
  absltest.main()
