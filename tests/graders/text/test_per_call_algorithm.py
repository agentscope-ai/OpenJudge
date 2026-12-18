# -*- coding: utf-8 -*-
"""
Unit Tests for the Per-Call ``algorithm`` Argument

``StringMatchGrader`` and ``SimilarityGrader`` document that the algorithm is
chosen at evaluation time. These tests pin that an ``algorithm`` passed to
``aevaluate`` is used instead of the constructor default.
"""

import pytest

from openjudge.graders.text.similarity import SimilarityGrader
from openjudge.graders.text.string_match import StringMatchGrader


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
