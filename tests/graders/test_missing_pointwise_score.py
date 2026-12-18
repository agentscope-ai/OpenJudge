# -*- coding: utf-8 -*-
"""Pointwise judgments require an explicit score."""

import pytest

from openjudge.evaluation_strategy.average_evaluation_strategy import (
    AverageEvaluationStrategy,
)
from openjudge.evaluation_strategy.voting_evaluation_strategy import (
    VotingEvaluationStrategy,
)
from openjudge.graders.llm_grader import LLMGrader
from openjudge.graders.schema import GraderError, GraderScore
from openjudge.models.base_chat_model import BaseChatModel
from openjudge.models.schema.oai.response import ChatResponse
from openjudge.runner.grading_runner import GradingRunner


class FixtureJudge(BaseChatModel):
    """Return a specific parsed verdict."""

    def __init__(self, verdict):
        super().__init__(model="fixture", stream=False)
        self.verdict = verdict

    async def achat(self, *args, **kwargs):
        """Return the fixture judge output."""
        return ChatResponse(role="assistant", content="", parsed=self.verdict.copy())


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("score", [None, 0, 0.75])
async def test_runner_distinguishes_missing_score_from_a_valid_score(score):
    """An omitted score is an evaluation error, while zero is a valid verdict."""
    verdict = {"reason": "fixture explanation"}
    if score is not None:
        verdict["score"] = score
    grader = LLMGrader(model=FixtureJudge(verdict), name="fixture", template="Score {answer}")
    runner = GradingRunner({"fixture": grader}, show_progress=False)

    results = await runner.arun([{"answer": "example"}])
    (result,) = results["fixture"]

    if score is None:
        assert isinstance(result, GraderError)
        assert "missing a score" in result.error.lower()
    else:
        assert isinstance(result, GraderScore)
        assert result.score == score
        assert result.reason == "fixture explanation"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy,expected",
    [(AverageEvaluationStrategy(num_evaluations=3), 4.5), (VotingEvaluationStrategy(num_votes=3), 4.0)],
)
@pytest.mark.parametrize("all_missing", [False, True])
async def test_repeated_scoring_filters_missing_judgments(strategy, expected, all_missing):
    """An invalid judgment does not discard the other repetitions."""
    missing = {"reason": "fixture explanation"}
    replies = iter([missing] * 3 if all_missing else [{**missing, "score": 5}, missing, {**missing, "score": 4}])

    class SequenceJudge(FixtureJudge):
        """Share the canned reply sequence across strategy copies."""

        async def achat(self, *args, **kwargs):
            return ChatResponse(role="assistant", content="", parsed=next(replies).copy())

    grader = LLMGrader(model=SequenceJudge(missing), name="fixture", template="Score {answer}", strategy=strategy)
    runner = GradingRunner({"fixture": grader}, show_progress=False)
    (result,) = (await runner.arun([{"answer": "example"}]))["fixture"]

    if all_missing:
        assert isinstance(result, GraderError)
    else:
        assert isinstance(result, GraderScore)
        assert result.score == expected
        assert "2 valid evaluations" in result.reason
