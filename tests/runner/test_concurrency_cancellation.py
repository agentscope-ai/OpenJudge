"""Cancellation must not leave a queued operation's coroutine unclosed."""

import asyncio
import inspect

import pytest

from openjudge.utils.concurrency import ConcurrencyManager

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_cancellation_closes_a_coroutine_waiting_for_capacity():
    """A queued coroutine is closed without being started when its task is cancelled."""
    manager = ConcurrencyManager(1)
    started = asyncio.Event()
    release = asyncio.Event()
    ran_queued = False

    async def occupy():
        started.set()
        await release.wait()

    async def queued():
        nonlocal ran_queued
        ran_queued = True

    holder = asyncio.create_task(manager.run_with_concurrency_control(occupy()))
    await asyncio.wait_for(started.wait(), timeout=1)
    operation = queued()
    waiter = asyncio.create_task(manager.run_with_concurrency_control(operation))
    try:
        await asyncio.sleep(0)  # Let the waiter reach the occupied semaphore.
        assert not waiter.done()
        assert inspect.getcoroutinestate(operation) == inspect.CORO_CREATED
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert not ran_queued
        assert inspect.getcoroutinestate(operation) == inspect.CORO_CLOSED
    finally:
        if not waiter.done():
            waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        operation.close()
        release.set()
        await holder

    async def next_operation():
        return "ok"

    assert await asyncio.wait_for(manager.run_with_concurrency_control(next_operation()), timeout=1) == "ok"


@pytest.mark.asyncio
async def test_cancellation_awaits_cleanup_of_a_running_coroutine():
    """An operation already running retains normal asynchronous cancellation cleanup."""
    manager = ConcurrencyManager(1)
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def operation():
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    task = asyncio.create_task(manager.run_with_concurrency_control(operation()))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned.is_set()
