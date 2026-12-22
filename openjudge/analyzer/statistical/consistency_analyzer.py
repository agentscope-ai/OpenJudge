# -*- coding: utf-8 -*-
"""Consistency analyzer for computing consistency scores between repeated evaluations.

This module provides an analyzer for computing the consistency of grader evaluations
by comparing results from repeated runs of the same grader on identical inputs.
"""

import math
from typing import List, Optional

import numpy as np
from loguru import logger
from pydantic import Field

from openjudge.analyzer.base_analyzer import AnalysisResult, BaseAnalyzer
from openjudge.graders.schema import GraderError, GraderResult, GraderScore


class ConsistencyAnalysisResult(AnalysisResult):
    """Result of consistency analysis for a grader.

    This class contains the computed consistency score for a grader.

    Attributes:
        consistency (float): The computed consistency score (correlation between repeated evaluations).

    Example:
        >>> result = ConsistencyAnalysisResult(
        ...     name="test_grader",
        ...     consistency=0.95,
        ...     metadata={"explanation": "High consistency between repeated evaluations"}
        ... )
        >>> print(result.name)
        test_grader
        >>> print(result.consistency)
        0.95
    """

    consistency: float = Field(
        default=0.0,
        description="The computed consistency score",
    )


class ConsistencyAnalyzer(BaseAnalyzer):
    """Analyzer for computing consistency scores of graders.

    This analyzer computes the consistency of a grader by comparing results from
    repeated evaluations on identical inputs. It calculates the correlation between
    scores from different runs to measure stability.

    The analyzer expects paired results from repeated evaluations of the same samples.

    Attributes:
        name (str): Name of the analyzer, defaults to "Consistency Analysis".

    Example:
        >>> analyzer = ConsistencyAnalyzer()
        >>> print(analyzer.name)
        Consistency Analysis
    """

    name: str = "Consistency Analysis"

    def analyze(
        self,
        dataset: List[dict],
        grader_results: List[GraderResult],
        another_grader_results: Optional[List[GraderResult]] = None,
        **kwargs,
    ) -> ConsistencyAnalysisResult:
        """Compute the consistency of a grader based on repeated evaluation results.

        Calculates the consistency score for a grader by comparing scores from two
        separate evaluations of the same inputs. Consistency is measured as the
        correlation between the two sets of scores.

        Args:
            dataset: The collection of data samples that were evaluated. In the legacy
                two-argument call, this is the first run's results instead.
            grader_results: The first run's results, or the second run's results in
                the legacy two-argument call.
            another_grader_results: The second run's results. Omit this argument
                to use the legacy two-argument call.
            **kwargs: Additional keyword arguments.

        Returns:
            ConsistencyAnalysisResult: The computed consistency analysis result containing
            consistency score and metadata with explanation.

        Raises:
            ValueError: If the two runs contain a different number of results.

        Example:
            >>> from openjudge.graders.schema import GraderScore
            >>> first_run = [
            ...     GraderScore(name="grader1", score=0.8, reason="High quality"),
            ...     GraderScore(name="grader1", score=0.3, reason="Low quality")
            ... ]
            >>> second_run = [
            ...     GraderScore(name="grader1", score=0.75, reason="High quality"),
            ...     GraderScore(name="grader1", score=0.35, reason="Low quality")
            ... ]
            >>> analyzer = ConsistencyAnalyzer()
            >>> result = analyzer.analyze(first_run, second_run)
            >>> print(result.name)
            Consistency Analysis
            >>> print(f"Consistency: {result.consistency:.2f}")
            Consistency: 1.00
        """
        # Select the call signature by argument presence, not whether a run is empty.
        if another_grader_results is None:
            first_run_results = dataset
            second_run_results = grader_results
        else:
            first_run_results = grader_results
            second_run_results = another_grader_results

        # Results are paired by position, so a length mismatch would silently
        # drop the tail of the longer run. Check before the empty-run shortcut
        # so one empty run is rejected rather than reported as 0.0.
        if len(first_run_results) != len(second_run_results):
            raise ValueError(
                "Both runs must have the same number of results, "
                f"got {len(first_run_results)} and {len(second_run_results)}",
            )

        if not first_run_results:
            logger.warning(
                "No results provided for consistency calculation",
            )
            return ConsistencyAnalysisResult(
                name=self.name,
                consistency=0.0,
                metadata={
                    "explanation": "No results provided for consistency calculation",
                },
            )

        # Collect scores from both runs
        first_run_scores = []
        second_run_scores = []
        # One entry per pair for coverage reporting; a pair counts as an error
        # when either run failed on that sample.
        paired_results = []

        # Iterate over paired results and extract scores
        for first_result, second_result in zip(first_run_results, second_run_results):
            if isinstance(second_result, GraderError) and not isinstance(first_result, GraderError):
                paired_results.append(second_result)
            else:
                paired_results.append(first_result)

            if not first_result or not second_result:
                continue

            if (
                isinstance(first_result, GraderScore)
                and isinstance(second_result, GraderScore)
                and math.isfinite(first_result.score)
                and math.isfinite(second_result.score)
            ):
                first_run_scores.append(first_result.score)
                second_run_scores.append(second_result.score)

        # Calculate consistency as correlation between the two runs
        if len(first_run_scores) < 2:
            consistency_score = 0.0
            explanation = "Insufficient data points for consistency calculation"
        else:
            try:
                # Calculate Pearson correlation coefficient
                correlation_matrix = np.corrcoef(first_run_scores, second_run_scores)
                consistency_score = correlation_matrix[0, 1]

                # Constant arrays usually give NaN, but a rounded mean can leave tiny
                # variance and a spurious ±1.0, so check zero variance directly as well.
                first_unique = min(first_run_scores) == max(first_run_scores)
                second_unique = min(second_run_scores) == max(second_run_scores)
                if first_unique or second_unique or np.isnan(consistency_score):
                    # If all values in either array are identical, perfect consistency if both arrays
                    # have constant values that match each other
                    if first_unique and second_unique and first_run_scores[0] == second_run_scores[0]:
                        consistency_score = 1.0
                    else:
                        # If one array has variance and the other doesn't, they're inconsistent
                        consistency_score = 0.0

                explanation = (
                    f"Consistency based on {len(first_run_scores)} paired evaluations: {consistency_score:.4f}"
                )
            except Exception as e:
                consistency_score = 0.0
                explanation = f"Error calculating consistency: {str(e)}"

        return ConsistencyAnalysisResult(
            name=self.name,
            consistency=consistency_score,
            metadata={
                **self._coverage_metadata(paired_results, len(first_run_scores), explanation),
                "paired_evaluations": len(first_run_scores),
            },
        )
