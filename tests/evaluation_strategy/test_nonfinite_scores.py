"""Repeated grading should not turn non-finite scores into an aggregate score."""

import pytest

from openjudge.evaluation_strategy.average_evaluation_strategy import (
    AverageEvaluationStrategy,
)
from openjudge.evaluation_strategy.voting_evaluation_strategy import (
    VotingEvaluationStrategy,
)
from openjudge.graders.schema import GraderScore


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
async def test_average_excludes_invalid_scores_and_reports_the_valid_count(bad):
    """A bad score cannot poison a mean or become its metadata template."""
    results = iter(
        [
            GraderScore(name="bad", score=bad, reason="invalid"),
            GraderScore(name="judge", score=0.4, reason="ok", metadata={"source": "valid"}),
            GraderScore(name="judge", score=0.8, reason="ok"),
        ]
    )

    async def call():
        return next(results)

    result = await AverageEvaluationStrategy(num_evaluations=3).execute(call)
    assert result.score == pytest.approx(0.6)
    assert result.name == "judge"
    assert result.metadata == {"source": "valid"}
    assert "2 valid evaluations out of 3" in result.reason


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
async def test_voting_excludes_invalid_scores_from_votes_and_tie_breaking(bad):
    """Only valid scores participate in voting, while metadata retains all responses."""
    original = [
        GraderScore(name="bad", score=bad, reason="invalid"),
        GraderScore(name="judge", score=0.8, reason="ok"),
        GraderScore(name="judge", score=0.8, reason="ok"),
    ]
    results = iter(original)

    async def call():
        return next(results)

    result = await VotingEvaluationStrategy(num_votes=3).execute(call)
    assert result.score == 0.8
    assert result.name == "judge"
    assert result.metadata["max_frequency"] == 2
    assert result.metadata["original_results"] == original
    assert "2" in result.reason and "3" in result.reason


@pytest.mark.asyncio
async def test_custom_tie_breaker_receives_only_finite_values():
    """Invalid votes do not influence user-supplied tie-breaking callbacks."""
    seen = []

    def choose(candidates, all_scores):
        seen.append((list(candidates), list(all_scores)))
        return min(candidates)

    results = iter(GraderScore(name="judge", score=value, reason="fixture") for value in (float("nan"), 0.4, 0.8))

    async def call():
        return next(results)

    result = await VotingEvaluationStrategy(num_votes=3, tie_breaker=choose).execute(call)
    assert result.score == 0.4
    assert seen == [([0.4, 0.8], [0.4, 0.8])]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", [AverageEvaluationStrategy(), VotingEvaluationStrategy()])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
async def test_all_invalid_scores_raise_instead_of_returning_a_nonfinite_result(strategy, bad):
    """A run with no usable score cannot produce a meaningful aggregate."""

    async def call():
        return GraderScore(name="judge", score=bad, reason="invalid")

    with pytest.raises(ValueError):
        await strategy.execute(call)
