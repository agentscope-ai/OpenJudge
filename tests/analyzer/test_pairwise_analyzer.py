# -*- coding: utf-8 -*-
"""Tests for the PairwiseAnalyzer."""

import pytest

from openjudge.analyzer.pairwise_analyzer import (
    PairwiseAnalysisResult,
    PairwiseAnalyzer,
)
from openjudge.graders.schema import GraderError, GraderScore


@pytest.mark.unit
class TestPairwiseAnalyzer:
    """Test suite for PairwiseAnalyzer."""

    def test_nonfinite_scores_do_not_become_wins(self):
        """A non-finite score must not bias the ranking toward either side."""
        dataset = [{"metadata": {"model_a": "a", "model_b": "b"}} for _ in range(4)]
        grader_results = [
            GraderScore(name="pairwise", score=1.0, reason="a wins"),
            GraderScore(name="pairwise", score=float("nan"), reason="invalid"),
            GraderScore(name="pairwise", score=float("inf"), reason="invalid"),
            GraderScore(name="pairwise", score=float("-inf"), reason="invalid"),
        ]

        result = PairwiseAnalyzer(model_names=["a", "b"]).analyze(dataset, grader_results)

        assert result.total_comparisons == 1
        assert result.win_rates == {"a": 1.0, "b": 0.0}
        assert result.metadata["valid_results"] == 1
        assert result.metadata["skipped_results"] == 3
        assert result.metadata["coverage_rate"] == 0.25

    @pytest.mark.parametrize("metadata", [None, ["a", "b"], "a vs b"])
    def test_analyze_skips_non_mapping_metadata(self, metadata: object) -> None:
        """A malformed row must not prevent scoring the next model pair."""
        dataset = [{"metadata": metadata}, {"metadata": {"model_a": "a", "model_b": "b"}}]
        results = [
            GraderScore(name="pairwise", score=1.0, reason="no model pair"),
            GraderScore(name="pairwise", score=0.0, reason="b wins"),
        ]

        result = PairwiseAnalyzer(model_names=["a", "b"]).analyze(dataset, results)

        assert result.total_comparisons == 1
        assert result.win_rates == {"a": 0.0, "b": 1.0}
        assert result.metadata["skipped_results"] == 1
        assert result.metadata["coverage_rate"] == 0.5

    def test_analyze_counts_only_valid_comparisons(self):
        """Test analyze method excludes failed comparisons from the total but reports them."""
        dataset = [
            {"metadata": {"model_a": "a", "model_b": "b"}},
            {"metadata": {"model_a": "a", "model_b": "b"}},
            {"metadata": {"model_a": "b", "model_b": "a"}},
        ]
        grader_results = [
            GraderScore(name="pairwise", score=1.0, reason="a wins"),
            GraderError(name="pairwise", reason="timeout", error="timeout"),
            GraderScore(name="pairwise", score=0.0, reason="a wins"),
        ]

        analyzer = PairwiseAnalyzer(model_names=["a", "b"])
        result = analyzer.analyze(dataset, grader_results)

        assert isinstance(result, PairwiseAnalysisResult)
        assert result.total_comparisons == 2
        assert result.win_rates["a"] == 1.0
        assert result.best_model == "a"
        assert result.metadata["total_samples"] == 3
        assert result.metadata["valid_results"] == 2
        assert result.metadata["error_results"] == 1
        assert "Analyzed 2 pairwise comparisons" in result.metadata["explanation"]
        assert "computed from 2 of 3 results" in result.metadata["explanation"]

    @pytest.mark.parametrize("models", [("retired", "b"), ("a", "retired"), ("a", "a")])
    def test_analyze_skips_unconfigured_and_self_comparisons(self, models):
        """Count only comparisons between different configured models."""
        model_a, model_b = models
        dataset = [
            {"metadata": {"model_a": "a", "model_b": "b"}},
            {"metadata": {"model_a": model_a, "model_b": model_b}},
        ]
        grader_results = [
            GraderScore(name="pairwise", score=1.0, reason="a wins"),
            GraderScore(name="pairwise", score=0.0, reason="second wins"),
        ]

        result = PairwiseAnalyzer(model_names=["a", "b"]).analyze(dataset, grader_results)

        assert result.total_comparisons == 1
        assert result.win_rates == {"a": 1.0, "b": 0.0}
        assert result.metadata["skipped_results"] == 1
        assert result.metadata["coverage_rate"] == 0.5

    @pytest.mark.parametrize("model_names", [["a", "b"], ["b", "a"]])
    @pytest.mark.parametrize("model_a, model_b", [("retired", "b"), ("a", "retired"), ("a", "a")])
    def test_invalid_pairs_alone_do_not_create_rankings(self, model_names, model_a, model_b):
        """Skipping every pair must leave the ranking empty in either model order."""
        dataset = [{"metadata": {"model_a": model_a, "model_b": model_b}}]
        results = [GraderScore(name="pairwise", score=1.0, reason="first wins")]

        result = PairwiseAnalyzer(model_names=model_names).analyze(dataset, results)

        assert result.total_comparisons == 0
        assert result.rankings == []
        assert result.best_model == result.worst_model == ""
        assert result.win_matrix == {"a": {"b": 0.0}, "b": {"a": 0.0}}
        assert result.metadata["skipped_results"] == 1
        assert result.metadata["coverage_rate"] == 0.0

    @pytest.mark.parametrize("count", [0, 1])
    def test_no_rankings_without_valid_comparisons(self, count: int) -> None:
        """Empty and failed runs have no winner or loser."""
        dataset = [{"metadata": {"model_a": "a", "model_b": "b"}}] * count
        results = [GraderError(name="pairwise", reason="timeout", error="timeout")] * count

        result = PairwiseAnalyzer(model_names=["a", "b"]).analyze(dataset, results)

        assert result.total_comparisons == 0
        assert result.rankings == []
        assert result.best_model == result.worst_model == ""
        assert result.win_rates == {"a": 0.0, "b": 0.0}
        assert result.metadata["error_results"] == count

    def test_rank_only_models_with_valid_comparisons(self) -> None:
        """Keep a zero-win participant in the rankings and omit an unscored model."""
        dataset = [
            {"metadata": {"model_a": "a", "model_b": "b"}},
            {"metadata": {"model_a": "b", "model_b": "c"}},
        ]
        results = [
            GraderScore(name="pairwise", score=1.0, reason="a wins"),
            GraderError(name="pairwise", reason="timeout", error="timeout"),
        ]

        result = PairwiseAnalyzer(model_names=["a", "b", "c"]).analyze(dataset, results)

        assert result.rankings == [("a", 1.0), ("b", 0.0)]
        assert result.best_model == "a"
        assert result.worst_model == "b"
        assert result.win_rates == {"a": 1.0, "b": 0.0, "c": 0.0}
        assert result.win_matrix["c"] == {"a": 0.0, "b": 0.0}

    def test_analyze_length_mismatch_raises(self):
        """Test analyze method rejects a results list that does not match the dataset length."""
        dataset = [
            {"metadata": {"model_a": "a", "model_b": "b"}},
            {"metadata": {"model_a": "a", "model_b": "b"}},
        ]
        grader_results = [
            GraderScore(name="pairwise", score=1.0, reason="a wins"),
        ]

        analyzer = PairwiseAnalyzer(model_names=["a", "b"])
        with pytest.raises(ValueError, match="same length"):
            analyzer.analyze(dataset, grader_results)
