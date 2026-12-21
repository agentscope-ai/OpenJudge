# -*- coding: utf-8 -*-
"""Tests for positive concurrency limits and fail-fast configuration."""

import asyncio
from contextvars import ContextVar
from typing import Any, Callable

import pytest

from openjudge.graders.base_grader import BaseGrader
from openjudge.graders.function_grader import FunctionGrader
from openjudge.graders.schema import GraderScore
from openjudge.runner.grading_runner import GradingRunner
from openjudge.runner.resource_executor import SemaphoreResourceExecutor
from openjudge.utils.concurrency import ConcurrencyManager

pytestmark = pytest.mark.unit


class LocalGrader(BaseGrader):
    """Return a deterministic score without a model or network dependency."""

    async def _aevaluate(self, **kwargs: Any) -> GraderScore:
        return GraderScore(name=self.name, score=1.0, reason="Local deterministic grade")


def make_runner(limit: int) -> GradingRunner:
    """Construct a runner with its default semaphore executor."""
    return GradingRunner({"local": LocalGrader(name="local")}, max_concurrency=limit, show_progress=False)


@pytest.mark.parametrize("factory", [SemaphoreResourceExecutor, ConcurrencyManager, make_runner])
@pytest.mark.parametrize("limit", [0, -1])
def test_nonpositive_concurrency_is_rejected(factory: Callable[[int], object], limit: int) -> None:
    """An invalid limit fails before any task can wait for a nonexistent permit."""
    with pytest.raises(ValueError, match="max_concurrency must be greater than 0"):
        factory(limit)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [0, -1])
async def test_invalid_limit_update_keeps_the_manager_usable(limit: int) -> None:
    """Reject a bad update without replacing the working semaphore."""
    manager = ConcurrencyManager(1)
    with pytest.raises(ValueError, match="max_concurrency must be greater than 0"):
        manager.set_max_concurrency(limit)

    async def operation() -> str:
        return "done"

    assert await asyncio.wait_for(manager.run_with_concurrency_control(operation()), timeout=1) == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("component", ["executor", "manager"])
async def test_positive_limits_still_bound_running_tasks(component: str) -> None:
    """Real operations observe the configured limit while queued work completes."""
    executor = SemaphoreResourceExecutor(2)
    manager = ConcurrencyManager(1)
    manager.set_max_concurrency(2)
    release = asyncio.Event()
    two_running = asyncio.Event()
    active = 0
    peak = 0

    async def operation(index: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            two_running.set()
        try:
            await release.wait()
            return index
        finally:
            active -= 1

    async def submit(index: int) -> int:
        if component == "executor":
            return await executor.submit(operation, index=index)
        return await manager.run_with_concurrency_control(operation(index))

    tasks = [asyncio.create_task(submit(index)) for index in range(4)]
    try:
        await asyncio.wait_for(two_running.wait(), timeout=1)
        assert active == 2
        release.set()
        assert await asyncio.wait_for(asyncio.gather(*tasks), timeout=1) == [0, 1, 2, 3]
        assert peak == 2
    finally:
        release.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_runner_with_positive_limit_completes_real_grading() -> None:
    """The public runner processes samples with a working default executor."""
    result = await asyncio.wait_for(make_runner(1).arun([{"query": "one"}, {"query": "two"}]), timeout=1)
    assert [grade.score for grade in result["local"]] == [1.0, 1.0]


@pytest.mark.asyncio
async def test_custom_executor_controls_its_own_capacity() -> None:
    """A custom executor still makes the runner's unused default limit irrelevant."""
    runner = GradingRunner(
        {"local": LocalGrader(name="local")},
        max_concurrency=0,
        executor=SemaphoreResourceExecutor(1),
        show_progress=False,
    )
    result = await asyncio.wait_for(runner.arun([{"query": "local"}]), timeout=1)
    assert result["local"][0].score == 1.0


@pytest.mark.asyncio
async def test_default_runner_bounds_pending_grades() -> None:
    """The default runner schedules only enough work to fill its executor."""
    existing_tasks = asyncio.all_tasks()
    release = asyncio.Event()
    first_grade = asyncio.Event()

    async def grade(index: int) -> GraderScore:
        first_grade.set()
        await release.wait()
        return GraderScore(name="local", score=float(index % 5), reason="Local grade")

    runner = GradingRunner({"local": FunctionGrader(grade, name="local")}, max_concurrency=2, show_progress=False)
    run = asyncio.create_task(runner.arun([{"index": i} for i in range(60)]))
    try:
        await asyncio.wait_for(first_grade.wait(), timeout=2)
        pending = asyncio.all_tasks() - existing_tasks - {run}
        assert len(pending) <= 2 * runner.max_concurrency
    finally:
        release.set()
        result = await asyncio.wait_for(run, timeout=2)

    assert [grade.score for grade in result["local"]] == [float(i % 5) for i in range(60)]


@pytest.mark.asyncio
async def test_default_runner_isolates_context_between_grades() -> None:
    """A worker starts each grade with the caller's context."""
    trace = ContextVar("trace", default="clean")
    trace.set("caller")

    async def grade(index: int) -> GraderScore:
        previous = trace.get()
        trace.set(str(index))
        return GraderScore(name="local", score=float(index), reason=previous)

    runner = GradingRunner({"local": FunctionGrader(grade, name="local")}, max_concurrency=1, show_progress=False)
    result = await runner.arun([{"index": i} for i in range(3)])
    assert [grade.reason for grade in result["local"]] == ["caller", "caller", "caller"]
    assert [grade.score for grade in result["local"]] == [0.0, 1.0, 2.0]
    assert trace.get() == "caller"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [1, 2])
@pytest.mark.parametrize("raise_during_cleanup", [False, True])
async def test_cancelled_runner_does_not_start_queued_grades(limit: int, raise_during_cleanup: bool) -> None:
    """Cancellation drains active grades even when they return a fallback or raise."""
    started = []
    cleaned = []
    active = asyncio.Event()
    cleaning = asyncio.Event()
    unblock = asyncio.Event()
    finish_cleanup = asyncio.Event()
    cancelling = 0

    async def grade(index: int) -> GraderScore:
        nonlocal cancelling
        started.append(index)
        if len(started) == limit:
            active.set()
        if index < limit:
            try:
                await unblock.wait()
            except asyncio.CancelledError:
                cancelling += 1
                if cancelling == limit:
                    cleaning.set()
                await finish_cleanup.wait()
                cleaned.append(index)
                if raise_during_cleanup:
                    raise RuntimeError("cleanup failed") from None
        return GraderScore(name="local", score=float(index), reason="Local grade")

    runner = GradingRunner({"local": FunctionGrader(grade, name="local")}, max_concurrency=limit, show_progress=False)
    cases = [{"index": index} for index in range(8)]
    run = asyncio.create_task(runner.arun(cases))
    try:
        await asyncio.wait_for(active.wait(), timeout=2)
        run.cancel()
        await asyncio.wait_for(cleaning.wait(), timeout=2)
        assert not run.done()
        finish_cleanup.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run, timeout=2)
        assert sorted(started) == sorted(cleaned) == list(range(limit))
    finally:
        unblock.set()
        finish_cleanup.set()
        if not run.done():
            run.cancel()
        await asyncio.gather(run, return_exceptions=True)

    results = await asyncio.wait_for(runner.arun(cases), timeout=2)
    assert [result.score for result in results["local"]] == [float(index) for index in range(8)]
