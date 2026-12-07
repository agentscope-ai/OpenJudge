"""Regression tests for pairwise tournament ranking cardinality."""

import pytest

from openjudge.evaluation_strategy.grpo_tournament_evaluation_strategy import (
    GRPOTournamentEvaluationStrategy,
)
from openjudge.graders.schema import GraderRank


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_rank", [[1], [1, 2, 3], [2, 1, 3]])
@pytest.mark.parametrize("debiased", [False, True])
@pytest.mark.parametrize("bad_order", ["forward", "reverse"])
async def test_tournament_skips_ranking_for_wrong_number_of_candidates(bad_rank, debiased, bad_order):
    async def grade(query, response_1, response_2):
        forward = response_1 == "a"
        rank = bad_rank if forward == (bad_order == "forward") else ([1, 2] if forward else [2, 1])
        return GraderRank(name="pairwise", rank=rank, reason="test")

    strategy = GRPOTournamentEvaluationStrategy(debiased=debiased)
    results = await strategy.execute(grade, query="q", responses=["a", "b"])

    # Without debiasing the reverse ordering is never requested.
    expected_comparisons = int(not debiased and bad_order == "reverse")
    assert [result.metadata["valid_comparisons"] for result in results] == [expected_comparisons] * 2
    assert [result.score for result in results] == ([1.0, -1.0] if expected_comparisons else [0.0, 0.0])


@pytest.mark.asyncio
async def test_invalid_pair_does_not_dilute_valid_tournament_results():
    async def grade(query, response_1, response_2):
        rank = [1] if (response_1, response_2) == ("a", "b") else [1, 2]
        return GraderRank(name="pairwise", rank=rank, reason="test")

    results = await GRPOTournamentEvaluationStrategy().execute(grade, query="q", responses=["a", "b", "c"])

    assert [result.metadata["valid_comparisons"] for result in results] == [1, 1, 2]
    assert [result.score for result in results] == [1.0, 1.0, -1.0]
