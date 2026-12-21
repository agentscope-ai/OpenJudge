# -*- coding: utf-8 -*-
"""
Unit Tests for the Per-Call ``algorithm`` Argument

``StringMatchGrader`` and ``SimilarityGrader`` document that the algorithm is
chosen at evaluation time. These tests pin that an ``algorithm`` passed to
``aevaluate`` is used instead of the constructor default.
"""

import pytest

from openjudge.graders.schema import GraderError, GraderScore
from openjudge.graders.text.similarity import SimilarityGrader
from openjudge.graders.text.string_match import StringMatchGrader
from openjudge.runner.grading_runner import GradingRunner


class TestStringMatchPerCallAlgorithm:
    """StringMatchGrader must honour a per-call algorithm."""

    @pytest.mark.asyncio
    async def test_per_call_algorithm_beats_constructor_default(self):
        grader = StringMatchGrader(algorithm="exact_match")

        result = await grader.aevaluate(
            reference_response="cat",
            response="The cat sat on the mat",
            algorithm="substring_match",
        )

        assert result.score == 1.0
        assert result.metadata["algorithm"] == "substring_match"

    @pytest.mark.asyncio
    async def test_constructor_algorithm_used_when_not_given(self):
        grader = StringMatchGrader(algorithm="exact_match")

        result = await grader.aevaluate(
            reference_response="cat",
            response="The cat sat on the mat",
        )

        assert result.score == 0.0
        assert result.metadata["algorithm"] == "exact_match"

    @pytest.mark.asyncio
    async def test_unknown_per_call_algorithm_raises(self):
        grader = StringMatchGrader()

        with pytest.raises(ValueError, match="Unknown algorithm"):
            await grader.aevaluate(reference_response="a", response="a", algorithm="nope")


class TestSimilarityPerCallAlgorithm:
    """SimilarityGrader must honour a per-call algorithm."""

    @pytest.mark.asyncio
    async def test_per_call_algorithm_beats_constructor_default(self):
        grader = SimilarityGrader(algorithm="bleu")

        result = await grader.aevaluate(
            reference_response="the cat sat on the mat",
            response="the cat sat",
            algorithm="jaccard",
        )

        assert result.metadata["algorithm"] == "jaccard"
        assert result.score == pytest.approx(0.6)

    @pytest.mark.asyncio
    async def test_unknown_per_call_algorithm_raises(self):
        grader = SimilarityGrader()

        with pytest.raises(ValueError, match="Unknown algorithm"):
            await grader.aevaluate(reference_response="a", response="a", algorithm="nope")


class TestRunnerAlgorithmColumn:
    """An ``algorithm`` column reaches the grader through GradingRunner unless a mapper hides it."""

    ROW = {
        "reference": "cat",
        "output": "The cat sat on the mat",
        "algorithm": "substring_match",
    }

    @staticmethod
    def _mapper():
        return {"reference_response": "reference", "response": "output"}

    @pytest.mark.asyncio
    async def test_column_without_mapper_overrides_the_algorithm(self):
        runner = GradingRunner(
            {"match": StringMatchGrader(algorithm="exact_match")},
            show_progress=False,
        )
        row = {"reference_response": "cat", "response": self.ROW["output"], "algorithm": "substring_match"}

        results = await runner.arun([row])

        assert results["match"][0].score == 1.0
        assert results["match"][0].metadata["algorithm"] == "substring_match"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "grader",
        [StringMatchGrader(algorithm="exact_match"), SimilarityGrader(algorithm="f1_score")],
    )
    async def test_mapper_keeps_metadata_column_out_of_the_grader(self, grader):
        row = {**self.ROW, "algorithm": "baseline-v2"}
        runner = GradingRunner({"match": (grader, self._mapper())}, show_progress=False)

        results = await runner.arun([row])

        assert isinstance(results["match"][0], GraderScore)
        assert results["match"][0].metadata["algorithm"] != "baseline-v2"

    @pytest.mark.asyncio
    async def test_mapper_selects_the_configured_algorithm(self):
        runner = GradingRunner(
            {"match": (StringMatchGrader(algorithm="exact_match"), self._mapper())},
            show_progress=False,
        )

        results = await runner.arun([self.ROW])

        assert results["match"][0].score == 0.0
        assert results["match"][0].metadata["algorithm"] == "exact_match"

    @pytest.mark.asyncio
    async def test_unknown_column_value_without_mapper_is_an_error(self):
        runner = GradingRunner(
            {"match": StringMatchGrader(algorithm="exact_match")},
            show_progress=False,
        )
        row = {"reference_response": "cat", "response": "cat", "algorithm": "baseline-v2"}

        results = await runner.arun([row])

        assert isinstance(results["match"][0], GraderError)
