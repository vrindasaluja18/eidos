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
"""Turn a Melting Pot substrate into a stream of observation vectors.

The rest of this package works on a plain array of observations. This module
is the only place that knows about substrates, and it imports them lazily so
that the analysis modules stay free of the deep learning dependencies and run
on a CPU with 8 GB of RAM.

An observation is reduced to a fixed-length vector by averaging each RGB frame
over a coarse spatial grid. The grid keeps the spatial layout (who is near
whom) while shrinking an ``88 x 88 x 3`` frame to a few dozen numbers, which
is what makes a few thousand steps fit in memory.
"""

import dataclasses
from collections.abc import Callable, Mapping, Sequence

import numpy as np


def frame_features(frame: np.ndarray, grid: int = 4) -> np.ndarray:
  """Pools an RGB frame onto a ``grid x grid`` spatial grid.

  The frame is split into ``grid`` bands along each spatial axis and each cell
  is averaged, so an ``88 x 88 x 3`` frame becomes ``4 x 4 x 3`` numbers.

  Args:
    frame: Array of shape ``(height, width, 3)``, any integer or float dtype.
    grid: Number of cells per spatial axis.

  Returns:
    A flattened vector of length ``grid * grid * 3``.

  Raises:
    ValueError: If the frame is not 3-D or ``grid`` does not divide the
      spatial dimensions.
  """
  frame = np.asarray(frame, dtype=np.float64)
  if frame.ndim != 3:
    raise ValueError(f'frame must be 3-D, got shape {frame.shape}.')
  height, width, channels = frame.shape
  if height % grid or width % grid:
    raise ValueError(
        f'frame {height}x{width} is not divisible into a {grid}x{grid} grid.'
    )
  pooled = frame.reshape(
      grid, height // grid, grid, width // grid, channels
  )
  return pooled.mean(axis=(1, 3)).ravel()


def observation_vector(
    observation: Mapping[str, np.ndarray],
    player: int = 0,
    grid: int = 4,
    keys: Sequence[str] = ('RGB',),
) -> np.ndarray:
  """Reduces one player's observation mapping to a single vector.

  Args:
    observation: A single player's observation mapping (the element of the
      sequence returned by the environment).
    player: Player index, used only to disambiguate per-player keys.
    grid: Spatial pooling grid for RGB frames.
    keys: Observation keys to concatenate, in order. Scalars are used as-is.

  Returns:
    A 1-D float vector.

  Raises:
    KeyError: If a requested key is absent from the observation.
  """
  del player
  parts = []
  for key in keys:
    if key not in observation:
      raise KeyError(f'key {key!r} not in observation {sorted(observation)}.')
    value = np.asarray(observation[key])
    if value.ndim == 3:
      parts.append(frame_features(value, grid=grid))
    else:
      parts.append(value.astype(np.float64).ravel())
  return np.concatenate(parts)


def random_policy(action_spec: Sequence, seed: int = 0) -> Callable[[], int]:
  """Returns a callable drawing a uniform random action for one player.

  Args:
    action_spec: The environment's ``action_spec()`` sequence; entry 0 is
      used for the number of discrete actions.
    seed: Seed for the generator.

  Returns:
    A function of no arguments returning a Python int action.
  """
  rng = np.random.default_rng(seed)
  num_values = int(action_spec[0].num_values)

  def policy() -> int:
    return int(rng.integers(num_values))

  return policy


def collect_rollout(
    substrate_name: str,
    num_steps: int = 400,
    player: int = 0,
    grid: int = 4,
    seed: int = 0,
    policy: Callable[[int | None, int], int] | None = None,
) -> 'Rollout':
  """Collects an observation stream from a substrate with random play.

  The substrate is imported lazily here so that importing this module does not
  pull in the deep learning stack.

  Args:
    substrate_name: Name of a substrate in ``meltingpot.substrate.SUBSTRATES``.
    num_steps: Number of environment steps to record.
    player: Which player's observation to record.
    grid: Spatial pooling grid for RGB frames.
    seed: Seed for the random policy.
    policy: Optional callable mapping a player index to an action; defaults to
      uniform random play for every player.

  Returns:
    A :class:`Rollout`.

  Raises:
    ValueError: If ``num_steps`` is not positive.
  """
  if num_steps < 1:
    raise ValueError(f'num_steps must be positive, got {num_steps}.')
  from meltingpot import substrate  # pylint: disable=g-import-not-at-top

  config = substrate.get_config(substrate_name)
  roles = config.default_player_roles
  num_players = len(roles)
  env = substrate.build(substrate_name, roles=roles)
  try:
    env.reset()
    specs = env.action_spec()
    rng = np.random.default_rng(seed)
    num_values = [int(spec.num_values) for spec in specs]
    rows = []
    for _ in range(num_steps):
      actions = [
          int(policy(i))
          if policy is not None
          else int(rng.integers(num_values[i]))
          for i in range(num_players)
      ]
      timestep = env.step(actions)
      rows.append(observation_vector(timestep.observation[player], grid=grid))
      if timestep.last():
        env.reset()
  finally:
    env.close()
  return Rollout(
      substrate=substrate_name,
      player=player,
      observations=np.asarray(rows, dtype=np.float64),
  )


@dataclasses.dataclass(frozen=True)
class Rollout:
  """A recorded observation stream from one player of a substrate.

  Attributes:
    substrate: Substrate name.
    player: Player index recorded.
    observations: Array of shape ``(steps, features)``.
  """

  substrate: str
  player: int
  observations: np.ndarray
