# -*- coding: utf-8 -*-
"""Tests for the F1ScoreAnalyzer."""

import numpy as np
import pytest

from openjudge.analyzer.validation import F1ScoreAnalysisResult, F1ScoreAnalyzer
from openjudge.analyzer.validation.precision_analyzer import PrecisionAnalyzer
from openjudge.analyzer.validation.recall_analyzer import RecallAnalyzer
from openjudge.graders.schema import GraderError, GraderScore


@pytest.mark.unit
class TestF1ScoreAnalyzer:
    """Test suite for F1ScoreAnalyzer."""

    def test_initialization(self):
        """Test successful initialization."""
        analyzer = F1ScoreAnalyzer()
        assert analyzer.name == "F1 Score Analysis"

    def test_binary_scores_match_precision_and_recall(self):
        """Thresholded scores use positive-class F1 for scalar 0/1 labels."""
        dataset = [{"label": 1}, {"label": 0}, {"label": 1}, {"label": 0}]
        grader_results = [
            GraderScore(name="test", score=score, reason="binary prediction") for score in (0.9, 0.1, 0.8, 0.2)
        ]

        result = F1ScoreAnalyzer().analyze(dataset, grader_results)

        assert result.precision == PrecisionAnalyzer().analyze(dataset, grader_results).precision == 1.0
        assert result.recall == RecallAnalyzer().analyze(dataset, grader_results).recall == 1.0
        assert result.f1_score == 1.0
        assert result.metadata["true_positives"] == 2
        assert result.metadata["false_positives"] == 0
        assert result.metadata["false_negatives"] == 0

    def test_binary_scores_count_false_positives_and_negatives(self):
        """Only the positive class contributes to binary F1 counts."""
        dataset = [{"label": 1}, {"label": 1}, {"label": 0}, {"label": 0}]
        grader_results = [
            GraderScore(name="test", score=score, reason="binary prediction") for score in (0.9, 0.2, 0.8, 0.1)
        ]

        result = F1ScoreAnalyzer().analyze(dataset, grader_results)

        assert result.precision == PrecisionAnalyzer().analyze(dataset, grader_results).precision == 0.5
        assert result.recall == RecallAnalyzer().analyze(dataset, grader_results).recall == 0.5
        assert result.f1_score == 0.5
        assert result.metadata["true_positives"] == 1
        assert result.metadata["false_positives"] == 1
        assert result.metadata["false_negatives"] == 1

    def test_binary_scores_use_configured_threshold(self):
        """A score equal to the threshold predicts the positive class."""
        dataset = [{"label": 1}, {"label": 0}]
        grader_results = [
            GraderScore(name="test", score=0.7, reason="positive"),
            GraderScore(name="test", score=0.69, reason="negative"),
        ]

        result = F1ScoreAnalyzer(prediction_threshold=0.7).analyze(dataset, grader_results)

        assert result.f1_score == 1.0
        assert result.metadata["true_positives"] == 1
        assert result.metadata["false_positives"] == 0
        assert result.metadata["false_negatives"] == 0

    def test_binary_scores_accept_numpy_scalar_labels(self):
        """Numeric labels from NumPy-backed datasets use binary F1 semantics."""
        dataset = [{"label": np.int64(1)}, {"label": np.int64(0)}]
        grader_results = [
            GraderScore(name="test", score=0.8, reason="positive"),
            GraderScore(name="test", score=0.2, reason="negative"),
        ]

        result = F1ScoreAnalyzer().analyze(dataset, grader_results)

        assert result.f1_score == 1.0

    def test_binary_timeout_is_excluded_from_f1_and_coverage_is_reported(self):
        """A failed positive evaluation is not a false negative."""
        dataset = [{"label": 1}, {"label": 1}]
        grader_results = [
            GraderScore(name="test", score=0.9, reason="positive"),
            GraderError(name="test", reason="timeout", error="timeout"),
        ]

        result = F1ScoreAnalyzer().analyze(dataset, grader_results)
        recall = RecallAnalyzer().analyze(dataset, grader_results)

        assert result.precision == result.recall == result.f1_score == 1.0
        assert result.recall == recall.recall
        assert result.metadata["true_positives"] == 1
        assert result.metadata["false_negatives"] == 0
        assert result.metadata["total_samples"] == 2
        assert result.metadata["valid_results"] == 1
        assert result.metadata["error_results"] == 1
        assert result.metadata["skipped_results"] == 0
        assert result.metadata["coverage_rate"] == 0.5
        assert "computed from 1 of 2 results" in result.metadata["explanation"]

    def test_explicit_predictions_keep_set_semantics_for_scalar_labels(self):
        """A supplied prediction set takes precedence over a scalar score."""
        dataset = [{"label": 1}, {"label": 0}]
        grader_results = [
            GraderScore(name="test", score=0.1, reason="explicit", metadata={"predictions": {1}}),
            GraderScore(name="test", score=0.9, reason="explicit", metadata={"predictions": {0}}),
        ]

        result = F1ScoreAnalyzer().analyze(dataset, grader_results)

        assert result.f1_score == 1.0
        assert result.metadata["true_positives"] == 2

    def test_analyze_perfect_f1_score(self):
        """Test analyze method with perfect F1 score."""
        # Prepare test data - perfect precision and recall
        dataset = [
            {"label": {1}},  # TP
            {"label": {0}},  # TN
            {"label": {1}},  # TP
            {"label": {0}},  # TN
        ]

        grader_results = [
            GraderScore(name="test", score=1.0, reason="Positive", metadata={"predictions": {1}}),
            GraderScore(name="test", score=0.0, reason="Negative", metadata={"predictions": {0}}),
            GraderScore(name="test", score=1.0, reason="Positive", metadata={"predictions": {1}}),
            GraderScore(name="test", score=0.0, reason="Negative", metadata={"predictions": {0}}),
        ]

        # Create analyzer and run analysis
        analyzer = F1ScoreAnalyzer()
        result = analyzer.analyze(dataset, grader_results, label_path="label")

        # Assertions
        assert isinstance(result, F1ScoreAnalysisResult)
        assert result.name == "F1 Score Analysis"
        assert result.f1_score == 1.0  # Perfect F1 score
        assert "explanation" in result.metadata
        assert "TP: 4, FP: 0, FN: 0" in result.metadata["explanation"]

    def test_analyze_imperfect_f1_score(self):
        """Test analyze method with imperfect F1 score."""
        # Prepare test data with some false positives and false negatives
        dataset = [
            {"label": {1}},  # TP
            {"label": {0}},  # FP
            {"label": {1}},  # FN
            {"label": {0}},  # TN
        ]

        grader_results = [
            GraderScore(name="test", score=1.0, reason="Positive", metadata={"predictions": {1}}),
            GraderScore(name="test", score=1.0, reason="Positive", metadata={"predictions": {1}}),  # False positive
            GraderScore(name="test", score=0.0, reason="Negative", metadata={"predictions": {0}}),  # False negative
            GraderScore(name="test", score=0.0, reason="Negative", metadata={"predictions": {0}}),
        ]

        # Create analyzer and run analysis
        analyzer = F1ScoreAnalyzer()
        result = analyzer.analyze(dataset, grader_results, label_path="label")

        # Assertions - 1 TP, 1 FP, 1 FN => Precision=0.5, Recall=0.5, F1=0.5
        assert isinstance(result, F1ScoreAnalysisResult)
        assert result.name == "F1 Score Analysis"
        assert "explanation" in result.metadata
        assert "TP: 2, FP: 2, FN: 2" in result.metadata["explanation"]

    def test_analyze_zero_f1_score(self):
        """Test analyze method with zero F1 score."""
        # Prepare test data with no true positives
        dataset = [
            {"label": {1}},  # FN
            {"label": {0}},  # FP
            {"label": {1}},  # FN
            {"label": {0}},  # FP
        ]

        grader_results = [
            GraderScore(name="test", score=0.0, reason="Negative", metadata={"predictions": {0}}),  # False negative
            GraderScore(name="test", score=1.0, reason="Positive", metadata={"predictions": {1}}),  # False positive
            GraderScore(name="test", score=0.0, reason="Negative", metadata={"predictions": {0}}),  # False negative
            GraderScore(name="test", score=1.0, reason="Positive", metadata={"predictions": {1}}),  # False positive
        ]

        # Create analyzer and run analysis
        analyzer = F1ScoreAnalyzer()
        result = analyzer.analyze(dataset, grader_results, label_path="label")

        # Assertions - 0 TP, 2 FP, 2 FN => Precision=0, Recall=0, F1=0
        assert isinstance(result, F1ScoreAnalysisResult)
        assert result.name == "F1 Score Analysis"
        assert result.f1_score == 0.0
        assert "explanation" in result.metadata
        assert "TP: 0, FP: 4, FN: 4" in result.metadata["explanation"]

    def test_analyze_empty_data(self):
        """Test analyze method with empty data."""
        # Create analyzer and run analysis with empty data
        analyzer = F1ScoreAnalyzer()
        result = analyzer.analyze([], [], label_path="label")

        # Assertions
        assert isinstance(result, F1ScoreAnalysisResult)
        assert result.name == "F1 Score Analysis"
        assert result.f1_score == 0.0
        assert "explanation" in result.metadata
        assert "No data or grader results provided for F1 score calculation" in result.metadata["explanation"]

    def test_analyze_length_mismatch_raises(self):
        """Test analyze method rejects a results list that does not match the dataset length."""
        dataset = [
            {"label": 1},
            {"label": 0},
        ]
        grader_results = [
            GraderScore(name="test", score=1.0, reason="Correct"),
        ]

        analyzer = F1ScoreAnalyzer()
        with pytest.raises(ValueError, match="same length"):
            analyzer.analyze(dataset, grader_results)

    def test_analyze_excludes_failed_set_results(self):
        """Failed set evaluations do not become false negatives."""
        dataset = [
            {"label": {"a"}},
            {"label": {"b"}},
        ]
        grader_results = [
            GraderScore(name="test", score=1.0, reason="Predicted", metadata={"predictions": {"a"}}),
            GraderError(name="test", reason="timeout", error="timeout"),
        ]

        analyzer = F1ScoreAnalyzer()
        result = analyzer.analyze(dataset, grader_results)

        assert isinstance(result, F1ScoreAnalysisResult)
        assert result.f1_score == 1.0
        assert result.metadata["false_negatives"] == 0
        assert result.metadata["total_samples"] == 2
        assert result.metadata["valid_results"] == 1
        assert result.metadata["error_results"] == 1
        assert result.metadata["skipped_results"] == 0
        assert result.metadata["coverage_rate"] == 0.5
        assert "computed from 1 of 2 results" in result.metadata["explanation"]
