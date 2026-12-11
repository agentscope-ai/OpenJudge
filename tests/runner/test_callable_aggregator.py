"""Exercise callable aggregators through the public grading runner."""

import pytest

from openjudge.graders.function_grader import FunctionGrader
from openjudge.graders.schema import GraderError, GraderScore
from openjudge.runner.aggregator.weighted_sum_aggregator import WeightedSumAggregator
from openjudge.runner.grading_runner import GradingRunner


def copy_score(results):
    """Use the only grader's score as the aggregate."""
    return GraderScore(name="copy_score", score=results["score"].score, reason="Copied score")


@pytest.mark.asyncio
@pytest.mark.parametrize("multiple_datasets", [False, True])
@pytest.mark.parametrize("kind", ["function", "function_list", "base_aggregator", "none"])
async def test_runner_aggregator_forms(kind, multiple_datasets):
    """A single function must work like its one-element-list equivalent."""

    async def evaluate(value):
        return GraderScore(name="score", score=value, reason="Supplied score")

    aggregators = {
        "function": copy_score,
        "function_list": [copy_score],
        "base_aggregator": WeightedSumAggregator(name="weighted_sum", weights={"score": 1.0}),
        "none": None,
    }
    runner = GradingRunner(
        {"score": FunctionGrader(evaluate, name="score")},
        aggregators=aggregators[kind],
        show_progress=False,
    )
    dataset = [{"value": 0.25}, {"value": 0.75}]
    if multiple_datasets:
        runs = await runner.arun_multiple_datasets([dataset, dataset[:1]])
    else:
        runs = [await runner.arun(dataset)]

    for run, expected in zip(runs, [[0.25, 0.75], [0.25]]):
        assert [result.score for result in run["score"]] == expected
        if kind == "none":
            assert set(run) == {"score"}
        else:
            key = "weighted_sum" if kind == "base_aggregator" else "copy_score"
            assert set(run) == {"score", key}
            assert [result.score for result in run[key]] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("weights", [{"quality": 1.0}, {"quality": 1.0, "diagnostics": 0.0}])
async def test_runner_reports_missing_weighted_score(weights):
    """An unweighted diagnostics score cannot mask a weighted judge failure."""

    async def evaluate_quality(value):
        if value is None:
            raise TimeoutError("Quality grader timed out")
        return GraderScore(name="quality", score=value, reason="Supplied score")

    async def evaluate_diagnostics(**kwargs):
        return GraderScore(name="diagnostics", score=1.0, reason="Diagnostics passed")

    runner = GradingRunner(
        {
            "quality": FunctionGrader(evaluate_quality, name="quality"),
            "diagnostics": FunctionGrader(evaluate_diagnostics, name="diagnostics"),
        },
        aggregators=WeightedSumAggregator(name="weighted_sum", weights=weights),
        show_progress=False,
    )

    results = await runner.arun([{"value": None}, {"value": 0.0}, {"value": 0.75}])
    missing, zero, nonzero = results["weighted_sum"]

    assert isinstance(missing, GraderError)
    assert "positively weighted" in missing.error
    assert "Quality grader timed out" in missing.metadata["components"]["quality"]["error"]
    assert missing.metadata["components"]["diagnostics"]["score"] == 1.0
    assert isinstance(zero, GraderScore)
    assert zero.score == 0.0
    assert isinstance(nonzero, GraderScore)
    assert nonzero.score == 0.75
