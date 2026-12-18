# -*- coding: utf-8 -*-
"""A reusable synchronous runner may execute on successive event loops."""

import asyncio

import pytest

from openjudge.graders.function_grader import FunctionGrader
from openjudge.graders.schema import GraderScore
from openjudge.runner.grading_runner import GradingRunner
from openjudge.runner.resource_executor.semaphore_resource_executor import (
    SemaphoreResourceExecutor,
)


@pytest.mark.unit
def test_runner_can_reuse_contended_executor_across_synchronous_runs():
    """Each run should keep the concurrency limit and score both cases."""
    active = 0
    peak = 0

    async def grade(value):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return GraderScore(name="fixture", score=value, reason="fixture")

    runner = GradingRunner(
        {"fixture": FunctionGrader(grade, name="fixture")},
        executor=SemaphoreResourceExecutor(1),
        show_progress=False,
    )
    data = [{"value": 0.25}, {"value": 0.75}]

    for _ in range(2):
        results = runner.run(data)["fixture"]
        assert all(isinstance(result, GraderScore) for result in results)
        assert [result.score for result in results] == [0.25, 0.75]
    assert peak == 1
