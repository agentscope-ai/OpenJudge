# -*- coding: utf-8 -*-
"""
A failed judge call is an error, not a score of 0.

Every judge reply is canned, no model is called.
"""

import inspect

import pytest

from openjudge.evaluation_strategy import (
    AverageEvaluationStrategy,
    VotingEvaluationStrategy,
)
from openjudge.grader_benchmark.agent_grader_registry import (
    AGENT_GRADER_REGISTRY,
    _import_grader_class,
)
from openjudge.graders.agent import MemoryAccuracyGrader, ResponseHelpfulnessGrader
from openjudge.graders.schema import GraderError, GraderScore
from openjudge.models.base_chat_model import BaseChatModel
from openjudge.models.schema.oai.response import ChatResponse
from openjudge.runner.grading_runner import GradingRunner

TIMEOUT = "judge timeout"

JUDGE_GRADERS = sorted(name for name, config in AGENT_GRADER_REGISTRY.items() if config["needs_model"])

INPUTS = {
    "query": "What is the weather in Paris?",
    "response": "It is sunny.",
    "observation": "The cabinet is closed.",
    "memory": "The cabinet is closed.",
    "plan": "Open the cabinet.",
    "action": "open cabinet",
    "reasoning": "The cabinet is closed, so I open it.",
    "reflection": "I saw a closed cabinet.",
    "tool_definitions": [{"name": "get_weather", "description": "Get the weather"}],
    "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}],
    "tool_responses": ["sunny"],
    "messages": [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "1", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}],
        },
        {"role": "tool", "tool_call_id": "1", "name": "get_weather", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."},
    ],
}


class CannedJudge(BaseChatModel):
    """Gives the next canned score on each call, or times out."""

    # Shared by reference, because graders with a strategy are deep-copied per call
    _queues = {}

    def __init__(self, *replies):
        super().__init__(model="canned", stream=False)
        self.key = id(self)
        self._queues[self.key] = list(replies)

    async def achat(self, *args, **kwargs):
        reply = self._queues[self.key].pop(0)
        if reply == TIMEOUT:
            raise TimeoutError(TIMEOUT)
        return ChatResponse(role="assistant", content="", parsed={"score": reply, "reason": "canned"})


def build(name, *replies):
    """Return the registry grader with a canned judge and the inputs it accepts."""
    grader_class = _import_grader_class(AGENT_GRADER_REGISTRY[name]["grader_class_import"])
    accepted = inspect.signature(grader_class._aevaluate).parameters
    inputs = {key: value for key, value in INPUTS.items() if key in accepted}
    return grader_class(model=CannedJudge(*replies)), inputs


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("name", JUDGE_GRADERS)
async def test_failed_judge_call_returns_an_error(name):
    grader, inputs = build(name, TIMEOUT)

    result = await grader.aevaluate(**inputs)

    assert isinstance(result, GraderError)
    assert TIMEOUT in result.error


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("name", [name for name in JUDGE_GRADERS if name != "trajectory_comprehensive"])
async def test_lowest_verdict_is_still_a_score(name):
    """trajectory_comprehensive is left out because it scores each step, not one value."""
    grader, inputs = build(name, 0)

    result = await grader.aevaluate(**inputs)

    assert isinstance(result, GraderScore)
    assert result.score <= 1.0
    assert result.reason == "canned"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_failed_calls_do_not_win_a_vote():
    grader = MemoryAccuracyGrader(
        model=CannedJudge(TIMEOUT, TIMEOUT, 1),
        strategy=VotingEvaluationStrategy(num_votes=3),
    )

    result = await grader.aevaluate(observation="closed", memory="closed")

    assert result.score == 1.0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_failed_calls_do_not_lower_an_average():
    grader = ResponseHelpfulnessGrader(
        model=CannedJudge(5, TIMEOUT, 4),
        strategy=AverageEvaluationStrategy(num_evaluations=3),
    )

    result = await grader.aevaluate(query="q", response="r")

    assert result.score == 4.5


@pytest.mark.unit
@pytest.mark.asyncio
async def test_runner_records_the_failed_sample_as_an_error():
    grader = ResponseHelpfulnessGrader(model=CannedJudge(5, TIMEOUT))
    runner = GradingRunner({"helpfulness": grader}, max_concurrency=1, show_progress=False)

    results = await runner.arun([{"query": "q", "response": "good"}, {"query": "q", "response": "also good"}])

    scores = [result.score for result in results["helpfulness"] if isinstance(result, GraderScore)]
    errors = [result for result in results["helpfulness"] if isinstance(result, GraderError)]
    assert scores == [5]
    assert len(errors) == 1
