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

import numpy as np
import pytest

from accuracy_checker.metrics import MetricsExecutor
from accuracy_checker.representation import (
    BERTNamedEntityRecognitionAnnotation, SequenceClassificationAnnotation, SequenceClassificationPrediction
)
from .common import DummyDataset


@pytest.mark.parametrize('metric, masked, unmasked', [
    ('ner_precision', 1.0, 0.5),
    ('ner_recall', 0.5, 0.5),
    ('ner_f_score', 2 / 3, 0.5),
])
@pytest.mark.parametrize('include_all_tokens', [False, True])
def test_ner_entity_scores(metric, masked, unmasked, include_all_tokens):
    dataset = DummyDataset({0: 'O', 1: 'B-PER'})
    config = {'type': metric, 'include_all_tokens': include_all_tokens}
    metrics = MetricsExecutor([config], dataset)
    mask = [1, 1, 1, 1, 0]
    annotation = BERTNamedEntityRecognitionAnnotation(
        'sentence', [], [], [], [1, 0, 1, 0, 0], valid_ids=mask, label_mask=mask
    )
    prediction = SequenceClassificationPrediction('sentence', np.eye(2)[[1, 0, 0, 0, 1]])

    item, = metrics.update_metrics_on_object(annotation, prediction)
    (_, result), = metrics.iterate_metrics([], [])
    expected = unmasked if include_all_tokens else masked
    assert item.result == pytest.approx([expected])
    assert result.evaluated_value == pytest.approx([expected])
    assert result.meta['names'] == ['PER']


@pytest.mark.parametrize('metric', ['ner_precision', 'ner_recall', 'ner_f_score', 'ner_accuracy'])
def test_ner_without_bert_masks(metric):
    metrics = MetricsExecutor([{'type': metric}], DummyDataset({0: 'O', 1: 'B-PER'}))
    annotation = SequenceClassificationAnnotation('sentence', [1, 0])
    prediction = SequenceClassificationPrediction('sentence', np.eye(2)[[1, 0]])

    metrics.update_metrics_on_object(annotation, prediction)
    (_, result), = metrics.iterate_metrics([], [])
    assert result.evaluated_value == pytest.approx(1.0)
