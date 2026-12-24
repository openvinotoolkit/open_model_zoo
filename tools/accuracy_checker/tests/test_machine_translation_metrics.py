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

import math

import pytest

from accuracy_checker.config import ConfigError
from accuracy_checker.metrics import MetricsExecutor
from accuracy_checker.representation import MachineTranslationAnnotation, MachineTranslationPrediction


@pytest.mark.parametrize('options, bigram_precision', [
    ({}, 0),
    ({'smooth': True}, 0.5),
    ({'smooth': True, 'smooth_method': 'floor'}, 0),
    ({'smooth': True, 'smooth_method': 'floor', 'smooth_value': 0.2}, 0.2),
    ({'smooth': True, 'smooth_method': 'add-k', 'smooth_value': 0}, 0),
    ({'smooth': True, 'smooth_method': 'add-k', 'smooth_value': 0.5}, 1 / 3),
    ({'smooth': True, 'smooth_method': 'add-k'}, 0.5),
])
def test_bleu_smoothing(options, bigram_precision):
    metrics = MetricsExecutor([{'type': 'bleu', 'max_order': 2, **options}])
    annotation = MachineTranslationAnnotation('sentence', reference=['green', 'tea'])
    prediction = MachineTranslationPrediction('sentence', translation=['green', 'apple'])
    expected = math.sqrt(0.5 * bigram_precision)

    item, = metrics.update_metrics_on_object(annotation, prediction)
    assert item.result == pytest.approx(expected)
    for _ in range(2):
        (_, result), = metrics.iterate_metrics([], [])
        assert result.evaluated_value == pytest.approx(expected)


def test_negative_smoothing_is_rejected():
    with pytest.raises(ConfigError):
        MetricsExecutor([{'type': 'bleu', 'smooth': True, 'smooth_method': 'floor', 'smooth_value': -1}])
