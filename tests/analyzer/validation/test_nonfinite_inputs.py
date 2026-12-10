"""Non-finite values must not silently change validation metrics or coverage."""

from decimal import Decimal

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

ANALYZERS = [
    (AccuracyAnalyzer, ("accuracy",)),
    (CorrelationAnalyzer, ("correlation",)),
    (F1ScoreAnalyzer, ("precision", "recall", "f1_score")),
    (FalseNegativeAnalyzer, ("false_negative_rate",)),
    (FalsePositiveAnalyzer, ("false_positive_rate",)),
    (PrecisionAnalyzer, ("precision",)),
    (RecallAnalyzer, ("recall",)),
]


@pytest.mark.parametrize("analyzer_type, fields", ANALYZERS)
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("bad_side", ["score", "label"])
def test_nonfinite_pair_is_excluded_from_metrics_and_coverage(analyzer_type, fields, bad_value, bad_side):
    """A non-finite input must not distort a metric or count toward its coverage."""
    dataset = [{"label": 0}, {"label": 1}, {"label": bad_value if bad_side == "label" else 1}]
    scores = [0.0, 1.0, bad_value if bad_side == "score" else 1.0]
    results = [GraderScore(name="judge", score=value, reason="fixture") for value in scores]
    analyzer = analyzer_type()
    expected = analyzer.analyze(dataset[:2], results[:2])
    actual = analyzer.analyze(dataset, results)
    for field in fields:
        assert getattr(actual, field) == pytest.approx(getattr(expected, field))
    assert actual.metadata["total_samples"] == 3
    assert actual.metadata["valid_results"] == 2
    assert actual.metadata["skipped_results"] == 1
    assert actual.metadata["coverage_rate"] == pytest.approx(2 / 3)


def test_f1_keeps_explicit_predictions_when_the_unused_score_is_nonfinite():
    """F1 set predictions remain usable when the unused scalar score is not finite."""
    dataset = [{"label": ["a"]}]
    results = [GraderScore(name="judge", score=float("nan"), reason="fixture", metadata={"predictions": ["a"]})]
    result = F1ScoreAnalyzer().analyze(dataset, results)
    assert result.f1_score == pytest.approx(1.0)
    assert result.metadata["valid_results"] == 1


def test_large_finite_integer_label_is_not_treated_as_nonfinite():
    """Labels need not fit in a float to remain valid."""
    result = AccuracyAnalyzer().analyze([{"label": 10**400}], [GraderScore(name="judge", score=1.0, reason="fixture")])
    assert result.accuracy == 0.0
    assert result.metadata["valid_results"] == 1


@pytest.mark.parametrize("bad_label", [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")])
def test_nonfinite_decimal_label_is_excluded(bad_label):
    """Non-finite decimal labels are excluded like float labels."""
    result = AccuracyAnalyzer().analyze(
        [{"label": bad_label}], [GraderScore(name="judge", score=1.0, reason="fixture")]
    )
    assert result.metadata["valid_results"] == 0
    assert result.metadata["skipped_results"] == 1


@pytest.mark.parametrize("analyzer_type, fields", ANALYZERS)
def test_only_nonfinite_scores_have_zero_coverage(analyzer_type, fields):
    """An entirely invalid run has no valid observations in any validation metric."""
    result = analyzer_type().analyze([{"label": 1}], [GraderScore(name="judge", score=float("nan"), reason="fixture")])
    for field in fields:
        assert getattr(result, field) == pytest.approx(0.0)
    assert result.metadata["valid_results"] == 0
    assert result.metadata["coverage_rate"] == 0.0


@pytest.mark.parametrize("analyzer_type, fields", ANALYZERS)
def test_score_constructed_without_a_value_is_skipped(analyzer_type, fields):
    """Missing score fields remain excluded even for manually constructed results."""
    result = analyzer_type().analyze([{"label": 1}], [GraderScore.model_construct(name="judge", reason="fixture")])
    for field in fields:
        assert getattr(result, field) == pytest.approx(0.0)
    assert result.metadata["valid_results"] == 0
