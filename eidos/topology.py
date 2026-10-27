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
"""Betti numbers of a point cloud, computed over GF(2) from scratch.

Two point clouds can share a covariance and still have different shape: a ring
and a Gaussian blob of the same width have the same second-order statistics
but Betti numbers ``(1, 1)`` and ``(1, 0)``. Covariance-based objectives
(VICReg, Barlow Twins) cannot tell them apart; homology can.

The Vietoris-Rips complex at radius ``eps`` joins any two points closer than
``eps`` into an edge and any triangle of mutually close points into a face.
Over the field GF(2) the Betti numbers are

``beta_0 = #vertices - rank(d_1)`` (connected components), and
``beta_1 = #edges - rank(d_1) - rank(d_2)`` (independent loops),

where ``d_1`` and ``d_2`` are the boundary maps of edges and triangles. Ranks
are computed by Gaussian elimination on bitsets, so no external homology
library is needed and the whole thing runs in a few MB on a CPU.

Only dimensions 0 and 1 are reported; loops are the structure that matters for
deciding whether a memoryless policy is enough.
"""

import dataclasses

import numpy as np
import scipy.spatial.distance


def gf2_rank(columns: list[int]) -> int:
  """Rank over GF(2) of a matrix given as integer bitmasks of its columns.

  Args:
    columns: Each entry is a Python int whose set bits are the row indices
      that are 1 in that column.

  Returns:
    The rank.
  """
  pivots: dict[int, int] = {}
  rank = 0
  for column in columns:
    value = column
    while value:
      pivot = value.bit_length() - 1
      if pivot in pivots:
        value ^= pivots[pivot]
      else:
        pivots[pivot] = value
        rank += 1
        break
  return rank


def _components(count: int, edges: np.ndarray) -> int:
  """Number of connected components of a graph given as an edge list.

  Args:
    count: Number of vertices.
    edges: Array of shape ``(m, 2)`` of vertex indices.

  Returns:
    The number of connected components.
  """
  parent = list(range(count))

  def find(a: int) -> int:
    while parent[a] != a:
      parent[a] = parent[parent[a]]
      a = parent[a]
    return a

  for i, j in edges:
    root_i, root_j = find(int(i)), find(int(j))
    if root_i != root_j:
      parent[root_i] = root_j
  return len({find(v) for v in range(count)})


def vietoris_rips_betti(
    points: np.ndarray,
    eps: float,
    distance: np.ndarray | None = None,
) -> tuple[int, int]:
  """Betti numbers ``(beta_0, beta_1)`` of the Rips complex at radius ``eps``.

  Args:
    points: Array of shape ``(n, d)``.
    eps: Rips radius.
    distance: Optional precomputed ``(n, n)`` distance matrix.

  Returns:
    ``(beta_0, beta_1)``.

  Raises:
    ValueError: If ``points`` is not 2-D.
  """
  points = np.asarray(points, dtype=np.float64)
  if points.ndim != 2:
    raise ValueError(f'points must be 2-D, got shape {points.shape}.')
  n = points.shape[0]
  if n == 0:
    return 0, 0
  if distance is None:
    distance = scipy.spatial.distance.squareform(
        scipy.spatial.distance.pdist(points)
    )
  adjacency = distance <= eps
  np.fill_diagonal(adjacency, False)

  # Edges, keyed by (i, j) with i < j.
  edge_index = {}
  edges = []
  rows, cols = np.triu_indices(n, k=1)
  for i, j in zip(rows, cols):
    if adjacency[i, j]:
      edge_index[(int(i), int(j))] = len(edges)
      edges.append((int(i), int(j)))
  edge_count = len(edges)
  if edge_count == 0:
    return n, 0

  # Higher neighbours of each vertex as a bitmask, so a triangle through an
  # edge (i, j) is read off as the set bits of mask[i] & mask[j]. This avoids
  # the cubic nested loop over vertices.
  mask = [0] * n
  for (i, j) in edges:
    mask[i] |= 1 << j

  # Boundary of edges: each edge is 1 at its two endpoints.
  d1_columns = [(1 << i) | (1 << j) for (i, j) in edges]
  rank_d1 = gf2_rank(d1_columns)
  beta_0 = n - rank_d1

  # Boundary of triangles: each triangle is the XOR of its three edges.
  d2_columns = []
  for (i, j) in edges:
    third = mask[i] & mask[j]
    while third:
      low = third & -third
      k = low.bit_length() - 1
      d2_columns.append(
          (1 << edge_index[(i, j)])
          ^ (1 << edge_index[(i, k)])
          ^ (1 << edge_index[(j, k)])
      )
      third ^= low
  rank_d2 = gf2_rank(d2_columns)
  beta_1 = edge_count - rank_d1 - rank_d2
  return int(beta_0), int(beta_1)


@dataclasses.dataclass(frozen=True)
class BettiCurve:
  """Betti numbers across a Rips filtration.

  Attributes:
    radii: Radii at which the complex was built, as a fraction of the maximum
      pairwise distance.
    beta_0: Components at each radius.
    beta_1: Loops at each radius.
  """

  radii: np.ndarray
  beta_0: np.ndarray
  beta_1: np.ndarray

  def peak_beta_1(self) -> tuple[int, float, float]:
    """Returns the largest loop count and the radius interval that attains it.

    Returns:
      ``(beta_1_max, radius_low, radius_high)``; the interval is where
      ``beta_1`` equals its maximum, which is the robust plateau to report.
    """
    best = int(self.beta_1.max()) if self.beta_1.size else 0
    where = np.flatnonzero(self.beta_1 == best)
    if where.size == 0:
      return best, 0.0, 0.0
    return best, float(self.radii[where[0]]), float(self.radii[where[-1]])

  def persistent_beta_1(self, min_run: int) -> tuple[int, float, float]:
    """Counts a loop only if it survives over a long radius interval.

    A noisy cloud produces short-lived spurious loops at small radii; a real
    cycle produces a plateau. This returns 1 when ``beta_1 >= 1`` holds over a
    run of at least ``min_run`` consecutive radii, together with that run's
    radius interval, and 0 otherwise.

    Args:
      min_run: Minimum number of consecutive radii with ``beta_1 >= 1``.

    Returns:
      ``(count, radius_low, radius_high)``.
    """
    alive = self.beta_1 >= 1
    best_len = 0
    best_start = -1
    start = None
    for i, flag in enumerate(alive):
      if flag and start is None:
        start = i
      elif not flag and start is not None:
        if i - start > best_len:
          best_len, best_start = i - start, start
        start = None
    if start is not None and len(alive) - start > best_len:
      best_len, best_start = len(alive) - start, start
    if best_len >= min_run:
      return (
          1,
          float(self.radii[best_start]),
          float(self.radii[best_start + best_len - 1]),
      )
    return 0, 0.0, 0.0


def betti_curve(
    points: np.ndarray, n_steps: int = 16, max_points: int = 100, seed: int = 0
) -> BettiCurve:
  """Betti numbers of a point cloud over a Rips filtration.

  The cloud is subsampled to ``max_points`` for tractability, standardised,
  and swept over radii from just above zero to the largest pairwise distance.
  The distance matrix is computed once and reused at every radius.

  Args:
    points: Array of shape ``(n, d)``.
    n_steps: Number of radii to evaluate.
    max_points: Maximum number of points kept (subsampled uniformly at
      random).
    seed: Seed for the subsample.

  Returns:
    A :class:`BettiCurve`.

  Raises:
    ValueError: If fewer than three points are available.
  """
  points = np.asarray(points, dtype=np.float64)
  if points.ndim != 2:
    raise ValueError(f'points must be 2-D, got shape {points.shape}.')
  if points.shape[0] < 3:
    raise ValueError('need at least three points for a filtration.')
  if points.shape[0] > max_points:
    rng = np.random.default_rng(seed)
    index = rng.choice(points.shape[0], size=max_points, replace=False)
    points = points[np.sort(index)]
  points = points - points.mean(axis=0, keepdims=True)
  scale = points.std(axis=0, keepdims=True)
  points = points / np.where(scale > 0, scale, 1.0)
  distance = scipy.spatial.distance.squareform(
      scipy.spatial.distance.pdist(points)
  )
  span = float(distance.max()) if distance.size else 0.0
  radii = np.linspace(0.05 * span, span, n_steps)
  beta_0 = np.empty(n_steps, dtype=np.int64)
  beta_1 = np.empty(n_steps, dtype=np.int64)
  for step, eps in enumerate(radii):
    beta_0[step], beta_1[step] = vietoris_rips_betti(
        points, float(eps), distance=distance
    )
  return BettiCurve(radii=radii, beta_0=beta_0, beta_1=beta_1)
