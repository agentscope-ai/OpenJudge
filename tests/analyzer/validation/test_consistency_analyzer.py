# -*- coding: utf-8 -*-
"""Tests for the ConsistencyAnalyzer."""

import pytest

from openjudge.analyzer.statistical import (
    ConsistencyAnalysisResult,
    ConsistencyAnalyzer,
)
from openjudge.graders.schema import GraderError, GraderScore


@pytest.mark.unit
class TestConsistencyAnalyzer:
    """Test suite for ConsistencyAnalyzer."""

    def test_initialization(self):
        """Test successful initialization."""
        analyzer = ConsistencyAnalyzer()
        assert analyzer.name == "Consistency Analysis"

    def test_analyze_perfect_consistency(self):
        """Test analyze method with perfect consistency."""
        # Prepare test data - two identical sets of results
        grader_results = [
            GraderScore(name="test", score=1.0, reason="Correct"),
            GraderScore(name="test", score=0.0, reason="Incorrect"),
            GraderScore(name="test", score=1.0, reason="Correct"),
            GraderScore(name="test", score=0.0, reason="Incorrect"),
        ]

        another_grader_results = [
            GraderScore(name="test", score=1.0, reason="Correct"),
            GraderScore(name="test", score=0.0, reason="Incorrect"),
            GraderScore(name="test", score=1.0, reason="Correct"),
            GraderScore(name="test", score=0.0, reason="Incorrect"),
        ]

        # Create analyzer and run analysis
        analyzer = ConsistencyAnalyzer()
        result = analyzer.analyze([], grader_results, another_grader_results)

        # Assertions
        assert isinstance(result, ConsistencyAnalysisResult)
        assert result.name == "Consistency Analysis"
        assert result.consistency == 1.0
        assert "explanation" in result.metadata
        assert "4 paired evaluations" in result.metadata["explanation"]

    def test_analyze_partial_consistency(self):
        """Test analyze method with partial consistency."""
        # Prepare test data with some differences
        grader_results = [
            GraderScore(name="test", score=1.0, reason="Correct"),
            GraderScore(name="test", score=0.0, reason="Incorrect"),
            GraderScore(name="test", score=1.0, reason="Correct"),
            GraderScore(name="test", score=0.0, reason="Incorrect"),
        ]

        another_grader_results = [
            GraderScore(name="test", score=1.0, reason="Correct"),
            GraderScore(name="test", score=1.0, reason="Incorrect"),  # Different from first run
            GraderScore(name="test", score=1.0, reason="Correct"),
            GraderScore(name="test", score=0.0, reason="Incorrect"),
        ]

        # Create analyzer and run analysis
        analyzer = ConsistencyAnalyzer()
        result = analyzer.analyze([], grader_results, another_grader_results)

        # Assertions
        assert isinstance(result, ConsistencyAnalysisResult)
        assert result.name == "Consistency Analysis"
        assert "explanation" in result.metadata
        assert "4 paired evaluations" in result.metadata["explanation"]

    def test_analyze_empty_data(self):
        """Test analyze method with empty data."""
        # Create analyzer and run analysis with empty data
        analyzer = ConsistencyAnalyzer()
        result = analyzer.analyze([], [], [])

        # Assertions
        assert isinstance(result, ConsistencyAnalysisResult)
        assert result.name == "Consistency Analysis"
        assert result.consistency == 0.0
        assert "explanation" in result.metadata
        assert "No results provided for consistency calculation" in result.metadata["explanation"]

    def test_analyze_mismatched_lengths(self):
        """Runs of different lengths are rejected instead of silently truncated."""
        grader_results = [
            GraderScore(name="test", score=1.0, reason="Correct"),
            GraderScore(name="test", score=0.0, reason="Incorrect"),
        ]

        another_grader_results = [
            GraderScore(name="test", score=1.0, reason="Correct"),
            GraderScore(name="test", score=0.0, reason="Incorrect"),
            GraderScore(name="test", score=1.0, reason="Extra"),  # Extra result
        ]

        analyzer = ConsistencyAnalyzer()
        with pytest.raises(ValueError, match="got 2 and 3"):
            analyzer.analyze([], grader_results, another_grader_results)
        with pytest.raises(ValueError, match="got 2 and 3"):
            analyzer.analyze(grader_results, another_grader_results)

    def test_failed_results_are_reported_in_coverage(self):
        """Pairs lost to grading errors are counted instead of hidden."""
        error = GraderError(name="test", reason="timeout", error="timeout")
        scores = [GraderScore(name="test", score=value, reason="ok") for value in [0.0, 1.0, 2.0]]
        first = [*scores, error, error]
        second = [*scores, error, scores[0]]

        result = ConsistencyAnalyzer().analyze([{}] * 5, first, second)

        assert result.consistency == pytest.approx(1.0)
        assert result.metadata["paired_evaluations"] == 3
        assert result.metadata["total_samples"] == 5
        assert result.metadata["valid_results"] == 3
        assert result.metadata["error_results"] == 2
        assert result.metadata["coverage_rate"] == pytest.approx(0.6)
        assert "computed from 3 of 5 results (2 errors, 0 skipped)" in result.metadata["explanation"]

    @pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf")])
    @pytest.mark.parametrize("bad_run", ["first", "second"])
    @pytest.mark.parametrize("legacy", [True, False])
    def test_nonfinite_scores_exclude_the_entire_pair(self, bad_score, bad_run, legacy):
        """Non-finite scores cannot contribute a pair or be mistaken for zero variance."""
        scores = [GraderScore(name="test", score=value, reason="ok") for value in [0.0, 1.0, 2.0]]
        invalid = GraderScore(name="test", score=bad_score, reason="invalid score")
        error = GraderError(name="test", reason="timeout", error="timeout")
        first = [scores[0], scores[1], invalid if bad_run == "first" else scores[2], error]
        second = [scores[0], scores[1], invalid if bad_run == "second" else scores[2], scores[0]]

        analyzer = ConsistencyAnalyzer()
        result = analyzer.analyze(first, second) if legacy else analyzer.analyze([{}] * 4, first, second)

        assert result.consistency == pytest.approx(1.0)
        assert result.metadata["paired_evaluations"] == 2
        assert result.metadata["valid_results"] == 2
        assert result.metadata["error_results"] == 1
        assert result.metadata["skipped_results"] == 1
        assert result.metadata["coverage_rate"] == pytest.approx(0.5)

    def test_only_nonfinite_pairs_do_not_report_perfect_consistency(self):
        """Matching infinities are unusable scores, not two matching constant runs."""
        invalid = GraderScore(name="test", score=float("inf"), reason="invalid score")

        result = ConsistencyAnalyzer().analyze([invalid, invalid], [invalid, invalid])

        assert result.consistency == 0.0
        assert result.metadata["paired_evaluations"] == 0
        assert result.metadata["skipped_results"] == 2
        assert result.metadata["coverage_rate"] == 0.0

    @pytest.mark.parametrize("second_scores, expected", [([0.0, 1.0, 2.0], 1.0), ([2.0, 1.0, 0.0], -1.0)])
    def test_legacy_two_argument_call(self, second_scores, expected):
        """The documented two-result-list call agrees with the current API."""
        first = [GraderScore(name="test", score=score, reason="ok") for score in [0.0, 1.0, 2.0]]
        second = [GraderScore(name="test", score=score, reason="ok") for score in second_scores]
        analyzer = ConsistencyAnalyzer()

        legacy = analyzer.analyze(first, second)
        current = analyzer.analyze([{}, {}, {}], first, second)

        assert legacy.consistency == pytest.approx(expected)
        assert legacy == current
        assert legacy.metadata["paired_evaluations"] == 3

    def test_legacy_both_runs_empty(self):
        """Two empty runs in the legacy API yield the existing no-results report."""
        result = ConsistencyAnalyzer().analyze([], [])

        assert result.consistency == 0.0
        assert result.metadata["explanation"] == "No results provided for consistency calculation"

    @pytest.mark.parametrize("legacy", [True, False])
    @pytest.mark.parametrize("first_empty", [True, False])
    def test_one_empty_run_is_rejected(self, first_empty, legacy):
        """One empty run is a length mismatch, not a 0.0 consistency score."""
        scores = [GraderScore(name="test", score=value, reason="ok") for value in [0.0, 1.0]]
        first, second = ([], scores) if first_empty else (scores, [])
        analyzer = ConsistencyAnalyzer()

        with pytest.raises(ValueError, match="got 0 and 2" if first_empty else "got 2 and 0"):
            if legacy:
                analyzer.analyze(first, second)
            else:
                analyzer.analyze([{}, {}], first, second)

    def test_explicit_empty_second_run_is_not_a_legacy_call(self):
        """The dataset must never stand in for an explicitly empty second run."""
        first = [GraderScore(name="test", score=value, reason="ok") for value in [0.0, 1.0]]

        with pytest.raises(ValueError, match="got 2 and 0"):
            ConsistencyAnalyzer().analyze([{}, {}], first, [])

    @pytest.mark.parametrize(
        "first_scores,second_scores,expected",
        [
            ([0.7, 0.7, 0.7], [0.1, 0.1, 0.1], 0.0),
            ([0.8, 0.8, 0.8], [0.1, 0.1, 0.1], 0.0),
            ([0.7, 0.7, 0.7], [0.7, 0.7, 0.7], 1.0),
        ],
    )
    def test_constant_runs_use_zero_variance_handling(self, first_scores, second_scores, expected):
        """Constant runs do not get a spurious correlation from rounding noise."""
        first = [GraderScore(name="test", score=score, reason="ok") for score in first_scores]
        second = [GraderScore(name="test", score=score, reason="ok") for score in second_scores]

        result = ConsistencyAnalyzer().analyze([{}] * 3, first, second)

        assert result.consistency == expected
