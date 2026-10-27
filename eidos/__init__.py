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
"""Measure the shape of a time series, then name the model class it needs.

Most modelling starts from a label. A series is called "Euclidean", or
"Markov", or "low-rank", and a model family is chosen from the label. This
package inverts that. It measures the actual mathematical invariants of the
data -- how many coordinates unfold it, how many independent directions it
spans, how far back the future depends on the past, whether it mixes -- and
names the least structured model that can represent it.

The guiding principle is that a book name for the data is a hypothesis, not a
fact. Every quantity here is computed by a named estimator with a stated
assumption, and every estimator is checked against synthetic systems whose
answer is known exactly.

Modules:

* ``delay``: Takens delay embedding, average mutual information (delay) and
  false nearest neighbours (dimension).
* ``spectrum``: Hankel/SVD effective rank with the Gavish-Donoho optimal
  hard threshold, participation ratio, and a Marchenko-Pastur noise edge.
* ``koopman``: dynamic mode decomposition (exact and Hankel-DMD) for
  frequencies, growth rates and a discrete Koopman operator.
* ``periodicity``: long-range autocorrelation, which separates an almost
  periodic (non-mixing) signal from chaos and noise.
* ``markov``: past/future canonical correlations for the dimension of a
  sufficient (Markov) state, with a block-permutation significance test.
* ``topology``: Betti numbers of a point cloud over GF(2), to tell a closed
  loop from a filled blob from noise.
* ``shapes``: assembles the above into a report and a model-class
  recommendation.
* ``rollout``: optional adapter that turns a Melting Pot substrate into an
  observation stream (requires meltingpot; skipped otherwise).
"""

from eidos import delay
from eidos import koopman
from eidos import periodicity
from eidos import markov
from eidos import rollout
from eidos import shapes
from eidos import spectrum
from eidos import topology

__all__ = [
    'delay',
    'koopman',
    'periodicity',
    'markov',
    'rollout',
    'shapes',
    'spectrum',
    'topology',
]
