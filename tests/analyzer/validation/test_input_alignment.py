# -*- coding: utf-8 -*-
"""Validate that labeled samples and grader outputs can be paired."""

import pytest

from openjudge.analyzer.validation import (
    AccuracyAnalyzer,
    CorrelationAnalyzer,
    F1ScoreAnalyzer,
    FalseNegativeAnalyzer,
    FalsePositiveAnalyzer,
    PrecisionAnalyzer,
    RecallAnalyzer,
)
from openjudge.graders.schema import GraderScore


@pytest.mark.parametrize(
    "analyzer_type",
    [
        AccuracyAnalyzer,
        CorrelationAnalyzer,
        F1ScoreAnalyzer,
        FalseNegativeAnalyzer,
        FalsePositiveAnalyzer,
        PrecisionAnalyzer,
        RecallAnalyzer,
    ],
)
@pytest.mark.parametrize("empty_side", ["dataset", "grader_results"])
def test_one_empty_input_is_a_length_mismatch(analyzer_type, empty_side):
    """A missing side must not appear as a successful zero-valued analysis."""
    dataset = [] if empty_side == "dataset" else [{"label": 1}]
    results = [] if empty_side == "grader_results" else [GraderScore(name="judge", score=1.0, reason="fixture")]
    with pytest.raises(ValueError, match=rf"same length, got {len(dataset)} and {len(results)}"):
        analyzer_type().analyze(dataset, results)
