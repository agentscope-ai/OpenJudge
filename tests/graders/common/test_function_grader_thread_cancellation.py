"""Cancellation must clean up awaitables returned later by synchronous graders."""

import asyncio
import gc
import inspect
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from openjudge.graders.function_grader import FunctionGrader
from openjudge.graders.schema import GraderScore

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize("return_kind", ["coroutine", "generator", "future"])
@pytest.mark.parametrize("return_before_cancel", [False, True])
async def test_cancelled_sync_wrapper_cleans_up_its_late_awaitable(
    return_kind: str, return_before_cancel: bool
) -> None:
    """An awaitable returned after cancellation is not left running or unclosed."""
    started = threading.Event()
    release = threading.Event()
    returned = threading.Event()
    result_future = asyncio.get_running_loop().create_future()
    made = []

    async def result():
        return GraderScore(name="sample", score=1.0, reason="Local grade")

    @types.coroutine
    def generator_result():
        yield from asyncio.sleep(0).__await__()
        return GraderScore(name="sample", score=1.0, reason="Local grade")

    def wrapper():
        started.set()
        assert release.wait(timeout=5)
        value = (
            result()
            if return_kind == "coroutine"
            else generator_result() if return_kind == "generator" else result_future
        )
        made.append(value)
        returned.set()
        return value

    task = asyncio.create_task(FunctionGrader(wrapper, name="sample").aevaluate())
    try:
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2), timeout=3)
        if return_before_cancel:
            release.set()
            # Keep the event loop from receiving the worker result before cancelling.
            assert returned.wait(timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        assert await asyncio.wait_for(asyncio.to_thread(returned.wait, 2), timeout=3)

        def is_cleaned():
            if return_kind == "coroutine":
                return inspect.getcoroutinestate(made[0]) == inspect.CORO_CLOSED
            if return_kind == "generator":
                return inspect.getgeneratorstate(made[0]) == inspect.GEN_CLOSED
            return result_future.cancelled()

        async def cleaned():
            while not is_cleaned():
                await asyncio.sleep(0.01)

        await asyncio.wait_for(cleaned(), timeout=2)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        for value in made:
            if inspect.iscoroutine(value) or inspect.isgenerator(value):
                value.close()
        result_future.cancel()


@pytest.mark.asyncio
async def test_cancellation_of_an_already_running_returned_coroutine() -> None:
    """An awaitable already handed to the caller keeps normal async cleanup."""
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def result():
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    def wrapper():
        return result()

    task = asyncio.create_task(FunctionGrader(wrapper, name="sample").aevaluate())
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()


@pytest.mark.asyncio
async def test_late_thread_exception_is_not_reported_as_unhandled() -> None:
    """A cancelled caller is not followed by an unobserved worker exception."""
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    unexpected = []
    started = threading.Event()
    release = threading.Event()
    failed = threading.Event()

    def wrapper():
        started.set()
        assert release.wait(timeout=5)
        failed.set()
        raise ValueError("late failure")

    loop.set_exception_handler(lambda _loop, context: unexpected.append(context))
    task = asyncio.create_task(FunctionGrader(wrapper, name="sample").aevaluate())
    try:
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        assert await asyncio.wait_for(asyncio.to_thread(failed.wait, 2), timeout=3)
        await asyncio.sleep(0.05)
        gc.collect()
        await asyncio.sleep(0)
        assert not unexpected
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        loop.set_exception_handler(previous_handler)


@pytest.mark.asyncio
async def test_late_failed_future_has_its_exception_consumed() -> None:
    """An already failed future returned after cancellation does not emit an unhandled warning."""
    started = threading.Event()
    release = threading.Event()
    consumed = asyncio.Event()

    class TrackingFuture(asyncio.Future):
        """Expose when the abandoned future's exception was retrieved."""

        def exception(self):
            consumed.set()
            return super().exception()

    future = TrackingFuture()
    future.set_exception(ValueError("late future failure"))

    def wrapper():
        started.set()
        assert release.wait(timeout=5)
        return future

    task = asyncio.create_task(FunctionGrader(wrapper, name="sample").aevaluate())
    try:
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.wait_for(consumed.wait(), timeout=2)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        future.exception()


def test_late_coroutine_is_closed_even_after_event_loop_is_closed() -> None:
    """The worker owns a late result even if its original event loop has gone away."""
    loop = asyncio.new_event_loop()
    started = threading.Event()
    release = threading.Event()
    returned = threading.Event()
    made = []

    async def result():
        return GraderScore(name="sample", score=1.0, reason="Local grade")

    def wrapper():
        started.set()
        assert release.wait(timeout=5)
        coroutine = result()
        made.append(coroutine)
        returned.set()
        return coroutine

    async def begin_and_cancel():
        task = asyncio.create_task(FunctionGrader(wrapper, name="sample").aevaluate())
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 2), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    try:
        loop.run_until_complete(begin_and_cancel())
        loop.close()
        release.set()
        assert returned.wait(timeout=2)
        deadline = time.monotonic() + 2
        while inspect.getcoroutinestate(made[0]) != inspect.CORO_CLOSED and time.monotonic() < deadline:
            time.sleep(0.01)
        assert inspect.getcoroutinestate(made[0]) == inspect.CORO_CLOSED
    finally:
        release.set()
        if not loop.is_closed():
            loop.close()
        for coroutine in made:
            coroutine.close()


def test_cancelling_a_queued_function_does_not_run_it() -> None:
    """Cancellation still removes work that has not started in the thread pool."""
    loop = asyncio.new_event_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    occupied = threading.Event()
    release = threading.Event()
    called = threading.Event()

    def block_worker():
        occupied.set()
        assert release.wait(timeout=5)

    def grade():
        called.set()
        return GraderScore(name="sample", score=1.0, reason="Local grade")

    async def exercise():
        blocker = loop.run_in_executor(None, block_worker)
        while not occupied.is_set():
            await asyncio.sleep(0.001)
        task = asyncio.create_task(FunctionGrader(grade, name="sample").aevaluate())
        await asyncio.sleep(0)
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.wait_for(blocker, timeout=2)
        await asyncio.sleep(0.05)
        assert not called.is_set()

    try:
        loop.run_until_complete(exercise())
    finally:
        release.set()
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()
