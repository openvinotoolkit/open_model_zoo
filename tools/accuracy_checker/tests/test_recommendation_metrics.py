"""
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

      http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from math import log2
from types import SimpleNamespace

import pytest

from accuracy_checker.metrics import MetricsExecutor
from accuracy_checker.representation import HitRatioAnnotation, HitRatioPrediction


@pytest.mark.parametrize('config, rank, hit', [
    ({'top_k': 1}, 2, 0),
    ({'top_k': 2}, 2, 1),
    ({}, 11, 0),
    ({'top_k': 11}, 11, 1),
])
def test_recommendation_cutoff(config, rank, hit):
    dataset = SimpleNamespace(name='test', config={}, metadata={'users_number': 1})
    metrics = MetricsExecutor([{'type': name, **config} for name in ('hit_ratio', 'ndcg')], dataset)
    for item in range(1, 12):
        identifier = ['u:0', f'i:{item}']
        metrics.update_metrics_on_object(
            HitRatioAnnotation(identifier, positive=item == rank),
            HitRatioPrediction(identifier, scores=1 / item)
        )

    scores = {result.name: result.evaluated_value for _, result in metrics.iterate_metrics([], [])}
    assert scores['hit_ratio'] == hit
    assert scores['ndcg'] == pytest.approx(hit / log2(rank + 1))
