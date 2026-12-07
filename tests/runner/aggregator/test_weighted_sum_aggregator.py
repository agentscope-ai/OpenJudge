# -*- coding: utf-8 -*-
"""
Tests for the WeightedSumAggregator class.
"""

from typing import Dict

import pytest

from openjudge.graders.schema import GraderError, GraderRank, GraderResult, GraderScore
from openjudge.runner.aggregator.weighted_sum_aggregator import WeightedSumAggregator


@pytest.mark.unit
class TestWeightedSumAggregator:
    """Test suite for WeightedSumAggregator"""

    def test_initialization(self):
        """Test successful initialization with and without weights"""
        # Test with weights
        weights = {"grader1": 0.6, "grader2": 0.4}
        aggregator = WeightedSumAggregator(name="test_agg", weights=weights)
        assert aggregator.name == "test_agg"
        assert aggregator.weights == weights

        # Test without weights
        aggregator_no_weights = WeightedSumAggregator(name="test_agg2")
        assert aggregator_no_weights.name == "test_agg2"
        assert aggregator_no_weights.weights == {}

    def test_empty_results(self):
        """Test aggregation with empty results"""
        aggregator = WeightedSumAggregator(name="test_agg")
        result = aggregator(grader_results={})

        assert isinstance(result, GraderError)
        assert result.name == "test_agg"
        assert result.reason == "No grader result to aggregate"
        assert result.error == "No grader result provided for aggregation"

    def test_equal_weight_aggregation(self):
        """Test aggregation with equal weights (default behavior)"""
        aggregator = WeightedSumAggregator(name="test_agg")

        results: Dict[str, GraderResult] = {
            "grader1": GraderScore(name="grader1", score=8.0, reason="Good response"),
            "grader2": GraderScore(name="grader2", score=6.0, reason="Average response"),
            "grader3": GraderScore(name="grader3", score=4.0, reason="Poor response"),
        }

        aggregated_result = aggregator(grader_results=results)

        assert isinstance(aggregated_result, GraderScore)
        assert aggregated_result.name == "test_agg"
        # Expected: (8.0 + 6.0 + 4.0) / 3 = 6.0
        assert aggregated_result.score == pytest.approx(6.0)
        assert "Weighted sum aggregation" in aggregated_result.reason

    def test_weighted_aggregation(self):
        """Test aggregation with custom weights"""
        weights = {"grader1": 0.5, "grader2": 0.3, "grader3": 0.2}
        aggregator = WeightedSumAggregator(name="test_agg", weights=weights)

        results: Dict[str, GraderResult] = {
            "grader1": GraderScore(name="grader1", score=10.0, reason="Excellent"),
            "grader2": GraderScore(name="grader2", score=5.0, reason="Average"),
            "grader3": GraderScore(name="grader3", score=0.0, reason="Poor"),
        }

        aggregated_result = aggregator(grader_results=results)

        assert isinstance(aggregated_result, GraderScore)
        assert aggregated_result.name == "test_agg"
        # Expected: (10.0 * 0.5 + 5.0 * 0.3 + 0.0 * 0.2) / (0.5 + 0.3 + 0.2) = 6.5
        assert aggregated_result.score == pytest.approx(6.5)
        assert "Weighted sum aggregation" in aggregated_result.reason

    def test_mixed_result_types(self):
        """Test aggregation with mixed result types (scores, errors, ranks)"""
        aggregator = WeightedSumAggregator(name="test_agg")

        results: Dict[str, GraderResult] = {
            "score_grader": GraderScore(name="score_grader", score=8.0, reason="Good"),
            "error_grader": GraderError(name="error_grader", error="Network error", reason="Failed"),
            "rank_grader": GraderRank(name="rank_grader", rank=[1, 2, 3], reason="Ranked"),
        }

        aggregated_result = aggregator(grader_results=results)

        assert isinstance(aggregated_result, GraderScore)
        assert aggregated_result.name == "test_agg"
        # Only the GraderScore should contribute to the final score
        assert aggregated_result.score == pytest.approx(8.0)
        assert "score_grader: 8.000" in aggregated_result.reason
        assert "error_grader: ERROR" in aggregated_result.reason
        assert "rank_grader: rank [1, 2, 3]" in aggregated_result.reason

    def test_zero_weight_aggregation(self):
        """Test aggregation when all weights are zero"""
        weights = {"grader1": 0.0, "grader2": 0.0}
        aggregator = WeightedSumAggregator(name="test_agg", weights=weights)

        results: Dict[str, GraderResult] = {
            "grader1": GraderScore(name="grader1", score=10.0, reason="Excellent"),
            "grader2": GraderScore(name="grader2", score=5.0, reason="Average"),
        }

        aggregated_result = aggregator(grader_results=results)

        assert isinstance(aggregated_result, GraderScore)
        assert aggregated_result.name == "test_agg"
        # With zero weights, final score should be 0.0
        assert aggregated_result.score == pytest.approx(0.0)

    def test_missing_weights(self):
        """Test aggregation when some graders don't have specified weights"""
        weights = {"grader1": 0.6}  # Only weight for grader1 specified
        aggregator = WeightedSumAggregator(name="test_agg", weights=weights)

        results: Dict[str, GraderResult] = {
            "grader1": GraderScore(name="grader1", score=10.0, reason="Excellent"),
            "grader2": GraderScore(name="grader2", score=5.0, reason="Average"),
        }

        # grader2 should get default weight of 0.0
        aggregated_result = aggregator(grader_results=results)

        assert isinstance(aggregated_result, GraderScore)
        assert aggregated_result.name == "test_agg"
        # Only grader1 contributes: (10.0 * 0.6) / 0.6 = 10.0
        assert aggregated_result.score == pytest.approx(10.0)

    def test_all_errors_return_error(self):
        """Test that a sample whose graders all failed is reported as an error, not a zero score"""
        weights = {"quality": 0.5, "safety": 0.5}
        aggregator = WeightedSumAggregator(name="test_agg", weights=weights)

        results: Dict[str, GraderResult] = {
            "quality": GraderError(name="quality", error="Request timed out", reason="Failed"),
            "safety": GraderError(name="safety", error="Rate limit exceeded", reason="Failed"),
        }

        aggregated_result = aggregator(grader_results=results)

        assert isinstance(aggregated_result, GraderError)
        assert not isinstance(aggregated_result, GraderScore)
        assert aggregated_result.name == "test_agg"
        assert "quality: Request timed out" in aggregated_result.error
        assert "safety: Rate limit exceeded" in aggregated_result.error
        assert aggregated_result.metadata["components"]["quality"] == {"error": "Request timed out"}

    def test_rank_only_results_return_error(self):
        """Test that rankings alone give the weighted sum nothing to aggregate"""
        aggregator = WeightedSumAggregator(name="test_agg")

        results: Dict[str, GraderResult] = {
            "rank_grader": GraderRank(name="rank_grader", rank=[2, 1], reason="Ranked"),
        }

        aggregated_result = aggregator(grader_results=results)

        assert isinstance(aggregated_result, GraderError)
        assert aggregated_result.name == "test_agg"
        assert "rank_grader: rank [2, 1]" in aggregated_result.reason

    def test_partial_errors_still_score_remaining_graders(self):
        """Test that one failed grader does not turn the other graders' scores into an error"""
        weights = {"quality": 0.5, "safety": 0.5}
        aggregator = WeightedSumAggregator(name="test_agg", weights=weights)

        results: Dict[str, GraderResult] = {
            "quality": GraderScore(name="quality", score=0.0, reason="Wrong answer"),
            "safety": GraderError(name="safety", error="Request timed out", reason="Failed"),
        }

        aggregated_result = aggregator(grader_results=results)

        assert isinstance(aggregated_result, GraderScore)
        assert aggregated_result.score == pytest.approx(0.0)

    @pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
    @pytest.mark.parametrize("bad_weight", [0.5, 0.0])
    def test_nonfinite_score_does_not_poison_weighted_result(self, invalid, bad_weight):
        """Exclude invalid scores, including a zero-weight NaN, and keep the reason visible."""
        aggregator = WeightedSumAggregator(name="test_agg", weights={"good": 0.5, "bad": bad_weight})
        results = {
            "good": GraderScore(name="good", score=0.8, reason="ok"),
            "bad": GraderScore(name="bad", score=invalid, reason="invalid"),
        }

        result = aggregator(results)

        assert isinstance(result, GraderScore)
        assert result.score == pytest.approx(0.8)
        assert "bad: ERROR" in result.reason

    @pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
    def test_only_nonfinite_scores_return_an_error(self, invalid):
        """An invalid number is not a usable score when every grader fails."""
        aggregator = WeightedSumAggregator(name="test_agg")
        result = aggregator({"bad": GraderScore(name="bad", score=invalid, reason="invalid")})

        assert isinstance(result, GraderError)
        assert "bad" in result.error
        assert "non-finite" in result.error
