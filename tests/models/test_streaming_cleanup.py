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
