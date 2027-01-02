# -*- coding: utf-8 -*-
"""Provider streams close when a consumer stops reading them."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from openai.types.chat import ChatCompletionChunk

from openjudge.models import OpenAIChatModel


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("close_method", ["close", "aclose"])
@pytest.mark.parametrize("stop_method", ["close-generator", "cancel-read"])
async def test_closing_chat_generator_releases_active_provider_stream(monkeypatch, close_method, stop_method):
    """Closing the public response iterator must release its underlying SDK stream."""

    reading = asyncio.Event()

    class ProviderStream:
        sent = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.sent:
                reading.set()
                await asyncio.Future()
            self.sent = True
            return ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="test-model",
                choices=[{"index": 0, "delta": {"content": "first fragment"}, "finish_reason": None}],
            )

    provider_stream = ProviderStream()
    close = AsyncMock()
    setattr(provider_stream, close_method, close)
    create = AsyncMock(return_value=provider_stream)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
    model = OpenAIChatModel(model="test-model", api_key="test-key", stream=True)
    response = await model.achat(messages=[{"role": "user", "content": "test"}])

    assert (await anext(response)).content == "first fragment"
    close.assert_not_awaited()
    if stop_method == "close-generator":
        await response.aclose()
    else:
        read = asyncio.create_task(anext(response))
        await reading.wait()
        read.cancel()
        with pytest.raises(asyncio.CancelledError):
            await read
    close.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("close_method", ["close", "aclose"])
@pytest.mark.parametrize("outcome", ["error", "completed"])
async def test_provider_stream_closes_on_error_and_completion(monkeypatch, close_method, outcome):
    """Mid-stream errors and normal completion must both release the provider stream."""

    class ProviderStream:
        step = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.step == 0:
                self.step = 1
                return ChatCompletionChunk(
                    id="test",
                    object="chat.completion.chunk",
                    created=1,
                    model="test-model",
                    choices=[{"index": 0, "delta": {"content": "first fragment"}, "finish_reason": None}],
                )
            if outcome == "error":
                raise RuntimeError("stream interrupted")
            raise StopAsyncIteration

    provider_stream = ProviderStream()
    close = AsyncMock()
    setattr(provider_stream, close_method, close)
    create = AsyncMock(return_value=provider_stream)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
    model = OpenAIChatModel(model="test-model", api_key="test-key", stream=True)
    response = await model.achat(messages=[{"role": "user", "content": "test"}])

    if outcome == "error":
        with pytest.raises(RuntimeError, match="stream interrupted"):
            _ = [chunk async for chunk in response]
    else:
        chunks = [chunk async for chunk in response]
        assert chunks[-1].content == "first fragment"

    await response.aclose()
    close.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_close_failure_does_not_mask_mid_stream_error(monkeypatch):
    """Stream cleanup exceptions must be logged without replacing the provider error."""

    class FailingStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise RuntimeError("upstream reset")

        async def close(self):
            raise OSError("socket already closed")

    create = AsyncMock(return_value=FailingStream())
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
    model = OpenAIChatModel(model="test-model", api_key="test-key", stream=True)
    response = await model.achat(messages=[{"role": "user", "content": "test"}])

    with pytest.raises(RuntimeError, match="upstream reset"):
        _ = [chunk async for chunk in response]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_structured_parse_error_still_closes_provider_stream_and_manager(monkeypatch):
    """Both derived stream and stream manager close cleanly when structured parsing fails."""
    from pydantic import BaseModel

    class Verdict(BaseModel):
        score: float
        reason: str

    class InnerStream:
        step = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.step == 0:
                self.step = 1
                return ChatCompletionChunk(
                    id="test",
                    object="chat.completion.chunk",
                    created=1,
                    model="qwen3",
                    choices=[
                        {"index": 0, "delta": {"role": "assistant", "content": '{"score": NaN}'}, "finish_reason": None}
                    ],
                )
            if self.step == 1:
                self.step = 2
                return ChatCompletionChunk(
                    id="test",
                    object="chat.completion.chunk",
                    created=1,
                    model="qwen3",
                    choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
                )
            raise StopAsyncIteration

    inner_stream = InnerStream()
    inner_close = AsyncMock()
    inner_stream.aclose = inner_close
    manager_close = AsyncMock()
    manager = SimpleNamespace(stream=lambda: inner_stream, close=manager_close)

    create = AsyncMock(return_value=manager)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
    model = OpenAIChatModel(model="qwen3", api_key="test-key", stream=True)
    response = await model.achat(messages=[{"role": "user", "content": "test"}], structured_model=Verdict)

    with pytest.raises(ValueError, match="Failed to decode JSON string"):
        _ = [chunk async for chunk in response]

    inner_close.assert_awaited_once()
    manager_close.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_stream_manager_closes_when_acquiring_inner_stream_fails(monkeypatch):
    """If a stream manager fails in stream(), its own close hook must still run."""
    manager_close = AsyncMock()

    def broken_stream():
        raise RuntimeError("failed to open inner stream")

    manager = SimpleNamespace(stream=broken_stream, close=manager_close)
    create = AsyncMock(return_value=manager)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
    model = OpenAIChatModel(model="test-model", api_key="test-key", stream=True)
    response = await model.achat(messages=[{"role": "user", "content": "test"}])

    with pytest.raises(RuntimeError, match="failed to open inner stream"):
        _ = [chunk async for chunk in response]

    manager_close.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_native_structured_stream_closes_before_final_yield_and_does_not_mask_errors(monkeypatch):
    """Native structured stream closes manager before yielding final verdict and never masks stream errors."""
    from pydantic import BaseModel

    class Verdict(BaseModel):
        score: float
        reason: str

    exited = False

    class ManagerOK:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            nonlocal exited
            exited = True

        def __aiter__(self):
            async def _gen():
                yield SimpleNamespace(
                    type="chunk",
                    chunk=SimpleNamespace(choices=[SimpleNamespace(index=0, delta=None, finish_reason="stop")]),
                )

            return _gen()

        async def get_final_completion(self):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        index=0,
                        finish_reason="stop",
                        message=SimpleNamespace(
                            role="assistant",
                            content='{"score": 0.9, "reason": "ok"}',
                            parsed=Verdict(score=0.9, reason="ok"),
                            model_dump=lambda: {"role": "assistant", "content": '{"score": 0.9, "reason": "ok"}'},
                        ),
                    )
                ]
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(stream=lambda **_kwargs: ManagerOK())))
    monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
    model = OpenAIChatModel(model="gpt-4o", api_key="test-key", stream=True)
    stream = await model.achat(messages=[{"role": "user", "content": "score"}], structured_model=Verdict)

    final_reply = await anext(stream)
    assert exited is True
    assert final_reply.parsed == {"score": 0.9, "reason": "ok"}

    class ManagerFailingExit:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            raise OSError("cleanup error")

        def __aiter__(self):
            async def _gen():
                raise RuntimeError("upstream stream failure")
                yield  # pragma: no cover

            return _gen()

    client.chat.completions.stream = lambda **_kwargs: ManagerFailingExit()
    stream = await model.achat(messages=[{"role": "user", "content": "score"}], structured_model=Verdict)
    with pytest.raises(RuntimeError, match="upstream stream failure"):
        _ = [reply async for reply in stream]
