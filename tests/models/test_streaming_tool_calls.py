# -*- coding: utf-8 -*-
"""Regression coverage for the final response when calls span several chunks."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from openai.types.chat import ChatCompletionChunk

from openjudge.models import LiteLLMChatModel, OpenAIChatModel


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "litellm"])
async def test_streaming_response_retains_interleaved_tool_calls(monkeypatch, provider):
    """Keep all argument fragments associated with the right call in the final response."""
    deltas = [
        {"role": "assistant", "content": "Looking it up"},
        {
            "tool_calls": [
                {"index": 0, "id": "call_a", "type": "function", "function": {"name": "lookup", "arguments": '{"q":'}},
                {"index": 1, "id": "call_b", "type": "function", "function": {"name": "record", "arguments": '{"n":'}},
            ],
        },
        {"tool_calls": [{"index": 1, "function": {"arguments": "2}"}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '"rain"}'}}]},
        {},
    ]

    if provider == "litellm":
        litellm = pytest.importorskip("litellm")
        chunk_type = litellm.ModelResponseStream
    else:
        chunk_type = ChatCompletionChunk

    async def response():
        for delta in deltas:
            yield chunk_type(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="test-model",
                choices=[{"index": 0, "delta": delta, "finish_reason": "tool_calls" if not delta else None}],
            )

    if provider == "openai":
        client = MagicMock()
        client.chat.completions.create = AsyncMock(return_value=response())
        monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
        model = OpenAIChatModel(model="test-model", api_key="test-key", stream=True)
    else:
        monkeypatch.setattr(litellm, "acompletion", AsyncMock(return_value=response()))
        model = LiteLLMChatModel(model="openai/test-model", api_key="test-key", stream=True)

    observed = []

    def callback(final_response):
        observed.append(final_response.tool_calls)

    stream = await model.achat(messages=[{"role": "user", "content": "Use my tools"}], callback=callback)
    chunks = [chunk async for chunk in stream]

    final_response = chunks[-1]
    assert final_response.content == "Looking it up"
    assert chunks[1].tool_calls[0]["function"]["arguments"] == '{"q":'
    assert final_response.tool_calls == [
        {"id": "call_a", "type": "function", "function": {"name": "lookup", "arguments": '{"q":"rain"}'}},
        {"id": "call_b", "type": "function", "function": {"name": "record", "arguments": '{"n":2}'}},
    ]
    assert observed == [final_response.tool_calls]
