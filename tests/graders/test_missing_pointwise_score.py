# -*- coding: utf-8 -*-
"""Pointwise judgments require an explicit score."""

import pytest

from openjudge.evaluation_strategy.average_evaluation_strategy import (
    AverageEvaluationStrategy,
)
from openjudge.evaluation_strategy.voting_evaluation_strategy import (
    VotingEvaluationStrategy,
)
from openjudge.graders.agent.response.response_helpfulness import (
    ResponseHelpfulnessGrader,
)
from openjudge.graders.common.correctness import CorrectnessGrader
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


def make_sequence_judge(verdicts):
    """Share a canned reply sequence across strategy copies."""
    replies = iter(verdicts)

    class SequenceJudge(FixtureJudge):
        async def achat(self, *args, **kwargs):
            return ChatResponse(role="assistant", content="", parsed=next(replies).copy())

    return SequenceJudge({})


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
    replies = [missing] * 3 if all_missing else [{**missing, "score": 5}, missing, {**missing, "score": 4}]
    grader = LLMGrader(model=make_sequence_judge(replies), name="fixture", template="Score {answer}", strategy=strategy)
    runner = GradingRunner({"fixture": grader}, show_progress=False)
    (result,) = (await runner.arun([{"answer": "example"}]))["fixture"]

    if all_missing:
        assert isinstance(result, GraderError)
    else:
        assert isinstance(result, GraderScore)
        assert result.score == expected
        assert "2 valid evaluations" in result.reason


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("grader_class", [ResponseHelpfulnessGrader, CorrectnessGrader])
async def test_wrapped_pointwise_grader_preserves_missing_score_error(grader_class):
    """The wrapper returns the original error, and a scored zero remains valid."""
    reason = "fixture explanation"
    grader = grader_class(model=make_sequence_judge([{"reason": reason}, {"score": 0, "reason": reason}]))
    error = await grader.aevaluate(query="question", response="answer")
    assert isinstance(error, GraderError)
    assert error.error == "Pointwise judge response is missing a score"
    assert error.reason == reason

    zero = await grader.aevaluate(query="question", response="answer")
    assert isinstance(zero, GraderScore)
    assert zero.score == 0
    assert zero.reason == reason


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("grader_class", [ResponseHelpfulnessGrader, CorrectnessGrader])
@pytest.mark.parametrize("scores,expected", [([5, None, 4], 4.5), ([5, None, 0], 2.5)])
async def test_wrapped_pointwise_grader_averages_only_valid_scores(grader_class, scores, expected):
    """Missing replies are skipped while a real zero stays in the average."""
    replies = [{"reason": "fixture explanation", **({"score": score} if score is not None else {})} for score in scores]
    grader = grader_class(model=make_sequence_judge(replies), strategy=AverageEvaluationStrategy(num_evaluations=3))
    result = await grader.aevaluate(query="question", response="answer")
    assert isinstance(result, GraderScore)
    assert result.score == expected
    assert "2 valid evaluations" in result.reason
