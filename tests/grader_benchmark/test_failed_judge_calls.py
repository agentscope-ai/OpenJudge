# -*- coding: utf-8 -*-
"""
Failed judge calls stay out of the benchmark accuracy and are reported.

Every judge reply is canned, no model is called. Expected values are worked out
by hand from the replies in each test.
"""

import json
from unittest.mock import AsyncMock

import pytest

from openjudge.grader_benchmark.agent_grader_registry import build_benchmark
from openjudge.grader_benchmark.benchmark import GraderBenchmark
from openjudge.graders.agent import ToolCallAccuracyGrader
from openjudge.graders.base_grader import BaseGrader
from openjudge.graders.schema import GraderError, GraderScore

RAISES = "raises"
RETURNS_ERROR = "returns GraderError"
FAILURES = [RAISES, RETURNS_ERROR]


class CannedGrader(BaseGrader):
    """Replies with the score stored in the sample, or fails in one of the two possible ways."""

    def __init__(self):
        super().__init__(name="canned")

    async def _aevaluate(self, reply, **kwargs):
        if reply == RAISES:
            raise TimeoutError("judge timeout")
        if reply == RETURNS_ERROR:
            return GraderError(name=self.name, error="judge timeout")
        return GraderScore(name=self.name, score=reply, reason="canned")

    @staticmethod
    def get_metadata():
        return {}


def make_benchmark(eval_mode="pairwise"):
    return GraderBenchmark(grader_class=CannedGrader, data_file="canned.json", eval_mode=eval_mode, needs_model=False)


def pair(chosen, rejected, sample_id="s"):
    """Build a sample; None means that the sample does not have this side."""
    sides = {"chosen": chosen, "rejected": rejected}
    return {
        "id": sample_id,
        "input": {},
        **{side: None if reply is None else {"response": {"reply": reply}} for side, reply in sides.items()},
    }


async def run_pairs(pairs):
    return await make_benchmark().evaluate_pairwise(CannedGrader(), pairs)


def counts(result):
    return result.accuracy, result.correct, result.total, result.status


@pytest.mark.unit
class TestPairwiseControls:
    """Samples without a failed call keep their result."""

    @pytest.mark.parametrize(
        "chosen, rejected, expected",
        [
            pytest.param(5, 1, (1.0, 4, 4, "success"), id="always_right"),
            pytest.param(1, 5, (0.0, 0, 4, "success"), id="always_wrong"),
            pytest.param(3, 3, (0.0, 0, 4, "success"), id="equal_scores_are_wrong"),
            pytest.param(0.5, None, (1.0, 4, 4, "success"), id="only_chosen_at_threshold"),
            pytest.param(0.4, None, (0.0, 0, 4, "success"), id="only_chosen_below_threshold"),
            pytest.param(None, 0.4, (1.0, 4, 4, "success"), id="only_rejected_below_threshold"),
            pytest.param(None, 0.5, (0.0, 0, 4, "success"), id="only_rejected_at_threshold"),
            pytest.param(None, None, (0.0, 0, 0, "no_samples"), id="no_sides"),
        ],
    )
    async def test_no_failed_calls(self, chosen, rejected, expected):
        result = await run_pairs([pair(chosen, rejected)] * 4)

        assert counts(result) == expected
        assert len(result.results) == result.total

    @pytest.mark.parametrize("missing, score", [("rejected", 1), ("chosen", 0)])
    async def test_missing_key_is_a_one_sided_sample(self, missing, score):
        """Leaving out the key is the same as setting it to null."""
        sample = pair(score, score)
        del sample[missing]

        result = await run_pairs([sample])

        assert counts(result) == (1.0, 1, 1, "success")


@pytest.mark.unit
class TestPairwiseFailedCalls:
    """A pair with a failed call is counted as failed, never as right or wrong."""

    @pytest.mark.parametrize("failure", FAILURES)
    @pytest.mark.parametrize("score", [0, 0.5, 1, 5])
    @pytest.mark.parametrize("failed_side", ["chosen", "rejected"])
    async def test_one_side_fails(self, failed_side, score, failure):
        replies = (failure, score) if failed_side == "chosen" else (score, failure)

        result = await run_pairs([pair(*replies)] * 4)

        assert counts(result) == (0.0, 0, 0, "all_failed")
        assert result.results == []
        assert result.failed == 4
        assert result.error_output.count(f"[s] {failed_side}: ") == 4
        assert "judge timeout" in result.error_output

    @pytest.mark.parametrize("failure", FAILURES)
    async def test_both_sides_fail(self, failure):
        """One right pair out of ten attempted, nine of them lost."""
        result = await run_pairs([pair(5, 1)] + [pair(failure, failure)] * 9)

        assert counts(result) == (1.0, 1, 1, "success")
        assert result.failed == 9

    async def test_one_sided_sample_with_failed_call(self):
        result = await run_pairs([pair(RAISES, None), pair(None, RETURNS_ERROR)])

        assert counts(result) == (0.0, 0, 0, "all_failed")
        assert result.failed == 2

    async def test_mixed_replies(self):
        """4 of 10 samples fail; 3 of the 6 scored ones are right, so 50%."""
        result = await run_pairs(
            [
                pair(5, 1, "right-1"),
                pair(4, 3, "right-2"),
                pair(1, 5, "wrong"),
                pair(2, 2, "tie"),
                pair(0.2, None, "only-chosen-wrong"),
                pair(None, 0.2, "only-rejected-right"),
                pair(1, RAISES, "failed-1"),
                pair(1, RETURNS_ERROR, "failed-2"),
                pair(5, RAISES, "failed-3"),
                pair(RAISES, RETURNS_ERROR, "failed-4"),
            ]
        )

        assert counts(result) == (0.5, 3, 6, "success")
        assert [(record["id"], record["is_correct"]) for record in result.results] == [
            ("right-1", True),
            ("right-2", True),
            ("wrong", False),
            ("tie", False),
            ("only-chosen-wrong", False),
            ("only-rejected-right", True),
        ]
        assert result.failed == 4

    @pytest.mark.parametrize("chosen, rejected", [(1, None), (None, 1)])
    async def test_registry_grader_times_out(self, chosen, rejected):
        """Same result through the registry, with a 1-5 grader and a mocked model."""

        async def achat(messages, **kwargs):
            score = chosen if "chosen_tool" in str(messages) else rejected
            if score is None:
                raise TimeoutError("judge timeout")
            parsed = {"score": score, "reason": "canned"}
            return AsyncMock(parsed=parsed, metadata=parsed, content=json.dumps(parsed))

        sample = {
            "id": "s",
            "input": {"query": "weather?", "context": {"tool_definitions": [{"name": "weather"}]}},
            "chosen": {"response": {"tool_calls": [{"name": "chosen_tool", "arguments": {}}]}},
            "rejected": {"response": {"tool_calls": [{"name": "rejected_tool", "arguments": {}}]}},
        }
        grader = ToolCallAccuracyGrader(model=AsyncMock(achat=achat))

        result = await build_benchmark("tool_call_accuracy").evaluate_pairwise(grader, [sample] * 4)

        assert counts(result) == (0.0, 0, 0, "all_failed")
        assert result.failed == 4


@pytest.mark.unit
class TestPointwiseFailedCalls:
    """Pointwise runs already dropped failed samples; now they report them."""

    @pytest.mark.parametrize("failure", FAILURES)
    async def test_failures_are_counted(self, failure):
        samples = [pair(reply, None) for reply in (0.9, 0.1, failure, failure)]

        result = await make_benchmark("pointwise").evaluate_pointwise(CannedGrader(), samples)

        assert counts(result) == (0.5, 1, 2, "success")
        assert result.failed == 2

    async def test_all_failed(self):
        result = await make_benchmark("pointwise").evaluate_pointwise(CannedGrader(), [pair(RAISES, None)] * 3)

        assert counts(result) == (0.0, 0, 0, "all_failed")
        assert result.failed == 3


@pytest.mark.unit
class TestSummary:
    """The printed summary of evaluate() and print_results()."""

    async def run(self, samples, tmp_path, capsys, eval_mode="pairwise"):
        (tmp_path / "canned.json").write_text(json.dumps(samples), encoding="utf-8")
        benchmark = make_benchmark(eval_mode)
        result = await benchmark.evaluate(local_dir=str(tmp_path))
        benchmark.print_results(result)
        return capsys.readouterr().out.splitlines()

    async def test_no_failures(self, tmp_path, capsys):
        lines = await self.run([pair(5, 1), pair(1, 5)], tmp_path, capsys)

        start = lines.index("Samples: 2")
        assert lines[start : start + 4] == ["Samples: 2", "Correct: 1", "Pairwise Accuracy: 50.00%", "=" * 60]
        assert not any("Failed" in line for line in lines)

    async def test_some_failed(self, tmp_path, capsys):
        lines = await self.run([pair(5, 1), pair(1, RAISES, "lost")], tmp_path, capsys)

        start = lines.index("Samples: 1")
        assert lines[start : start + 3] == ["Samples: 1", "Correct: 1", "Pairwise Accuracy: 100.00%"]
        assert lines[start + 3].startswith("Failed: 1 ")
        assert "  [lost] rejected: TimeoutError: judge timeout" in lines
        assert not any(line.startswith("Error cases") for line in lines)

    @pytest.mark.parametrize("eval_mode, label", [("pairwise", "Pairwise"), ("pointwise", "Pointwise")])
    async def test_all_failed_prints_no_percentage(self, eval_mode, label, tmp_path, capsys):
        lines = await self.run([pair(RAISES, 1)] * 2, tmp_path, capsys, eval_mode)

        assert f"{label} Accuracy: N/A" in lines
        assert "Samples: 0" in lines
        assert any(line.startswith("Failed: 2 ") for line in lines)
        assert not any("%" in line for line in lines)
