"""Aggregator output names must not silently overwrite other runner results."""

import asyncio

import pytest

from openjudge.graders.function_grader import FunctionGrader
from openjudge.graders.schema import GraderScore
from openjudge.runner.aggregator.weighted_sum_aggregator import WeightedSumAggregator
from openjudge.runner.grading_runner import GradingRunner

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("multiple_datasets", [False, True])
@pytest.mark.parametrize("collision", ["grader", "aggregator"])
async def test_duplicate_output_names_fail_before_grading(multiple_datasets: bool, collision: str) -> None:
    """Reject ambiguous result keys before starting potentially expensive graders."""
    calls = []

    async def grade(value: float) -> GraderScore:
        calls.append(value)
        return GraderScore(name="score", score=value, reason="Local grade")

    if collision == "grader":
        aggregators = [WeightedSumAggregator(name="score", weights={"score": 1.0})]
        duplicate = "score"
    else:
        aggregators = [
            WeightedSumAggregator(name="combined", weights={"score": 1.0}),
            WeightedSumAggregator(name="combined", weights={"score": 1.0}),
        ]
        duplicate = "combined"

    runner = GradingRunner({"score": FunctionGrader(grade, name="score")}, aggregators=aggregators, show_progress=False)
    with pytest.raises(ValueError, match=duplicate):
        if multiple_datasets:
            await runner.arun_multiple_datasets([[{"value": 0.5}]])
        else:
            await runner.arun([{"value": 0.5}])
    assert not calls


async def test_changed_aggregator_names_are_rechecked_on_each_run() -> None:
    """Changing an aggregator name cannot introduce silent data loss."""

    async def grade(value: float) -> GraderScore:
        return GraderScore(name="score", score=value, reason="Local grade")

    aggregator = WeightedSumAggregator(name="combined", weights={"score": 1.0})
    runner = GradingRunner({"score": FunctionGrader(grade, name="score")}, aggregators=aggregator, show_progress=False)
    result = await runner.arun([{"value": 0.5}])
    assert result["score"][0].score == result["combined"][0].score == 0.5

    aggregator.name = "score"
    with pytest.raises(ValueError, match="score"):
        await runner.arun([{"value": 0.5}])


async def test_duplicate_callable_aggregator_names_are_rejected() -> None:
    """Two ordinary callables sharing a result key are ambiguous too."""

    async def grade(value: float) -> GraderScore:
        return GraderScore(name="score", score=value, reason="Local grade")

    def first(results):
        return results["score"]

    def second(results):
        return results["score"]

    second.__name__ = first.__name__
    runner = GradingRunner(
        {"score": FunctionGrader(grade, name="score")}, aggregators=[first, second], show_progress=False
    )
    with pytest.raises(ValueError, match="Duplicate.*first"):
        await runner.arun([{"value": 0.5}])


async def test_in_flight_run_keeps_its_original_output_keys() -> None:
    """Concurrent configuration edits cannot replace results in an active run."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def grade(value: float) -> GraderScore:
        started.set()
        await release.wait()
        return GraderScore(name="score", score=value, reason="Local grade")

    aggregator = WeightedSumAggregator(name="combined", weights={"score": 1.0})
    runner = GradingRunner({"score": FunctionGrader(grade, name="score")}, aggregators=aggregator, show_progress=False)
    running = asyncio.create_task(runner.arun([{"value": 0.5}]))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        aggregator.name = "score"
        runner.grader_configs["combined"] = runner.grader_configs["score"]
    finally:
        release.set()
    result = await asyncio.wait_for(running, timeout=2)
    assert set(result) == {"score", "combined"}
    assert result["score"][0].score == result["combined"][0].score == 0.5
    with pytest.raises(ValueError, match="score"):
        await runner.arun([{"value": 0.5}])
