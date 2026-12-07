"""Concurrent batch runs must not change a runner's progress preference."""

import asyncio

import pytest

from openjudge.graders.function_grader import FunctionGrader
from openjudge.graders.schema import GraderScore
from openjudge.runner.grading_runner import GradingRunner

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("cancel_second", [False, True])
async def test_overlapping_batches_preserve_progress_setting(cancel_second: bool) -> None:
    """A later batch ending after an earlier one cannot overwrite its progress preference."""
    started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]

    async def grade(index: int) -> GraderScore:
        started[index].set()
        await release[index].wait()
        return GraderScore(name="local", score=index, reason="Local grade")

    runner = GradingRunner({"local": FunctionGrader(grade, name="local")}, show_progress=True)
    first = asyncio.create_task(runner.arun_multiple_datasets([[{"index": 0}]]))
    second = None
    try:
        await asyncio.wait_for(started[0].wait(), timeout=2)
        second = asyncio.create_task(runner.arun_multiple_datasets([[{"index": 1}]]))
        await asyncio.wait_for(started[1].wait(), timeout=2)
        release[0].set()
        await asyncio.wait_for(first, timeout=2)
        if cancel_second:
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(second, timeout=2)
        else:
            release[1].set()
            await asyncio.wait_for(second, timeout=2)
        assert runner.show_progress is True
    finally:
        for event in release:
            event.set()
        tasks = [task for task in (first, second) if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_standalone_run_keeps_progress_while_batch_is_active(capsys) -> None:
    """Suppressing a batch's inner bars does not suppress an independent run."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def grade(index: int) -> GraderScore:
        if index == 0:
            started.set()
            await release.wait()
        return GraderScore(name="local", score=index, reason="Local grade")

    runner = GradingRunner({"local": FunctionGrader(grade, name="local")}, show_progress=True)
    batch = asyncio.create_task(runner.arun_multiple_datasets([[{"index": 0}]]))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        capsys.readouterr()  # Discard the batch's own progress bar.
        await asyncio.wait_for(runner.arun([{"index": 1}]), timeout=2)
        assert "Evaluating a dataset" in capsys.readouterr().err
    finally:
        release.set()
        await asyncio.wait_for(batch, timeout=2)


async def test_batch_shows_only_its_own_progress_bar(capsys) -> None:
    """A batch keeps its outer progress bar while hiding its dataset bars."""

    async def grade(index: int) -> GraderScore:
        return GraderScore(name="local", score=index, reason="Local grade")

    runner = GradingRunner({"local": FunctionGrader(grade, name="local")}, show_progress=True)
    await runner.arun_multiple_datasets([[{"index": 0}], [{"index": 1}]])
    output = capsys.readouterr().err
    assert "Evaluating 2 datasets" in output
    assert "Evaluating a dataset" not in output


async def test_batch_does_not_suppress_a_different_runner(capsys) -> None:
    """A nested independent runner retains its own progress preference."""

    async def nested_grade(index: int) -> GraderScore:
        return GraderScore(name="nested", score=index, reason="Local grade")

    nested = GradingRunner({"nested": FunctionGrader(nested_grade, name="nested")}, show_progress=True)

    async def grade(index: int) -> GraderScore:
        await nested.arun([{"index": index}])
        return GraderScore(name="local", score=index, reason="Local grade")

    runner = GradingRunner({"local": FunctionGrader(grade, name="local")}, show_progress=True)
    await runner.arun_multiple_datasets([[{"index": 0}]])
    assert "Evaluating a dataset" in capsys.readouterr().err


async def test_batch_keeps_progress_suppressed_for_overridden_arun() -> None:
    """Runner subclasses see the same inner-run progress setting as before."""
    seen = []

    class CustomRunner(GradingRunner):
        """Observe the public progress setting at the override boundary."""

        async def arun(self, dataset, *args, **kwargs):
            seen.append(self.show_progress)
            return await super().arun(dataset, *args, **kwargs)

    async def grade(index: int) -> GraderScore:
        return GraderScore(name="local", score=index, reason="Local grade")

    runner = CustomRunner({"local": FunctionGrader(grade, name="local")}, show_progress=True)
    await runner.arun_multiple_datasets([[{"index": 0}]])
    await runner.arun([{"index": 1}])
    assert seen == [False, True]


async def test_setting_changed_during_batch_is_preserved() -> None:
    """Completing an in-flight batch cannot undo a user's preference change."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def grade(index: int) -> GraderScore:
        started.set()
        await release.wait()
        return GraderScore(name="local", score=index, reason="Local grade")

    runner = GradingRunner({"local": FunctionGrader(grade, name="local")}, show_progress=True)
    batch = asyncio.create_task(runner.arun_multiple_datasets([[{"index": 0}]]))
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        runner.show_progress = False
    finally:
        release.set()
        await asyncio.wait_for(batch, timeout=2)
    assert runner.show_progress is False
