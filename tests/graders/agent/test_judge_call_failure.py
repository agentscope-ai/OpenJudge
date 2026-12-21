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
    build_benchmark,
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


ABSENT = "absent"


def memory_text(sample_id, side):
    return f"Memory of {side} in sample {sample_id}: the cabinet is closed."


class JudgeByMemory(BaseChatModel):
    """Answers by the memory text in the prompt, so the call order does not matter."""

    def __init__(self, cases):
        super().__init__(model="canned", stream=False)
        self.replies = {
            memory_text(sample_id, side): reply
            for sample_id, chosen, rejected in cases
            for side, reply in (("chosen", chosen), ("rejected", rejected))
        }

    async def achat(self, messages, **kwargs):
        prompt = str(messages)
        (reply,) = [reply for memory, reply in self.replies.items() if memory in prompt]
        if reply == TIMEOUT:
            raise TimeoutError(TIMEOUT)
        return ChatResponse(role="assistant", content="", parsed={"score": reply, "reason": "canned"})


def memory_sample(sample_id, chosen, rejected):
    """A memory_accuracy sample; ABSENT leaves that side out of the sample."""
    sample = {"id": sample_id, "input": {"context": {"task_context": "Inventory the room"}}}
    for side, reply in (("chosen", chosen), ("rejected", rejected)):
        if reply != ABSENT:
            sample[side] = {
                "response": {"observation": "The cabinet is closed.", "memory": memory_text(sample_id, side)}
            }
    return sample


async def run_memory_benchmark(cases):
    """Run build_benchmark("memory_accuracy") on (sample id, chosen reply, rejected reply) cases."""
    grader = MemoryAccuracyGrader(model=JudgeByMemory(cases))
    samples = [memory_sample(*case) for case in cases]
    return await build_benchmark("memory_accuracy").evaluate_pairwise(grader, samples)


def counts(result):
    return result.accuracy, result.correct, result.total, result.status


@pytest.mark.unit
@pytest.mark.asyncio
class TestMemoryAccuracyBenchmark:
    """build_benchmark("memory_accuracy") end to end, with the judge reply set per side.

    The grader turns a judge score above 0.5 into 1.0 and anything else into 0.0.
    """

    @pytest.mark.parametrize(
        "chosen, rejected, failed_sides",
        [
            pytest.param(TIMEOUT, 0, ["chosen"], id="chosen_fails_rejected_real_zero"),
            pytest.param(TIMEOUT, 1, ["chosen"], id="chosen_fails_rejected_one"),
            pytest.param(1, TIMEOUT, ["rejected"], id="rejected_fails_chosen_one"),
            pytest.param(0, TIMEOUT, ["rejected"], id="rejected_fails_chosen_real_zero"),
            pytest.param(TIMEOUT, TIMEOUT, ["chosen", "rejected"], id="both_fail"),
            pytest.param(TIMEOUT, ABSENT, ["chosen"], id="only_side_fails"),
        ],
    )
    async def test_failed_call_on_a_present_side(self, chosen, rejected, failed_sides):
        result = await run_memory_benchmark([("m", chosen, rejected)])

        assert counts(result) == (0.0, 0, 0, "all_failed")
        assert result.results == []
        assert result.failed == 1
        assert result.error_output.splitlines() == [f"[m] {side}: Evaluation error: {TIMEOUT}" for side in failed_sides]

    @pytest.mark.parametrize(
        "chosen, rejected, expected",
        [
            pytest.param(1, 0, (1.0, 1, 1, "success"), id="successful_pair_right"),
            pytest.param(0, 1, (0.0, 0, 1, "success"), id="successful_pair_wrong"),
            pytest.param(0, 0, (0.0, 0, 1, "success"), id="real_zero_tie_is_wrong"),
            pytest.param(1, ABSENT, (1.0, 1, 1, "success"), id="rejected_absent_chosen_one"),
            pytest.param(0, ABSENT, (0.0, 0, 1, "success"), id="rejected_absent_chosen_real_zero"),
            pytest.param(ABSENT, 0, (1.0, 1, 1, "success"), id="chosen_absent_rejected_real_zero"),
            pytest.param(ABSENT, 1, (0.0, 0, 1, "success"), id="chosen_absent_rejected_one"),
        ],
    )
    async def test_scored_pair(self, chosen, rejected, expected):
        """Sides that are absent keep the one-sided 0.5 threshold."""
        result = await run_memory_benchmark([("m", chosen, rejected)])

        assert counts(result) == expected
        assert result.failed == 0
        assert result.error_output == ""

    async def test_mixed_batch(self):
        """3 of 7 samples fail; 2 of the 4 scored ones are right, so 50%."""
        result = await run_memory_benchmark(
            [
                ("right", 1, 0),
                ("tie", 0, 0),
                ("only-chosen-zero", 0, ABSENT),
                ("only-rejected-zero", ABSENT, 0),
                ("chosen-fails", TIMEOUT, 0),
                ("rejected-fails", 1, TIMEOUT),
                ("both-fail", TIMEOUT, TIMEOUT),
            ]
        )

        assert counts(result) == (0.5, 2, 4, "success")
        assert [(record["id"], record["is_correct"]) for record in result.results] == [
            ("right", True),
            ("tie", False),
            ("only-chosen-zero", False),
            ("only-rejected-zero", True),
        ]
        assert result.failed == 3
        assert [line.split(":")[0] for line in result.error_output.splitlines()] == [
            "[chosen-fails] chosen",
            "[rejected-fails] rejected",
            "[both-fail] chosen",
            "[both-fail] rejected",
        ]
