# -*- coding: utf-8 -*-
"""Regression coverage for the final response when calls span several chunks."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai.types.chat import ChatCompletionChunk

from openjudge.models import LiteLLMChatModel, OpenAIChatModel


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "litellm"])
@pytest.mark.parametrize("finish_reason", ["tool_calls", "stop", "length", None])
async def test_streaming_response_retains_interleaved_tool_calls(monkeypatch, provider, finish_reason):
    """Keep the deltas and finalize calls only when the provider finishes successfully."""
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
    ]
    if finish_reason == "length":
        deltas.pop()  # The first tool still has unterminated arguments.
    if finish_reason is not None:
        deltas.append({})

    events = [
        {
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test-model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": None if delta else finish_reason}],
        }
        for delta in deltas
    ]

    async def response():
        for event in events:
            yield ChatCompletionChunk(**event)

    def respond(request):
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        if finish_reason is not None:
            body += "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    observed = []

    def callback(final_response):
        observed.append(final_response.tool_calls)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        if provider == "openai":
            model = OpenAIChatModel(
                model="test-model",
                api_key="test-key",
                stream=True,
                base_url="https://model.invalid/v1",
                client_args={"http_client": client},
            )
        else:
            lite_client = SimpleNamespace(acompletion=AsyncMock(return_value=response()))
            monkeypatch.setitem(sys.modules, "litellm", lite_client)
            model = LiteLLMChatModel(model="openai/test-model", api_key="test-key", stream=True)

        stream = await model.achat(messages=[{"role": "user", "content": "Use my tools"}], callback=callback)
        if finish_reason in {"length", None}:
            chunks = []
            with pytest.raises(ValueError, match="Tool-call stream did not finish successfully"):
                async for chunk in stream:
                    chunks.append(chunk)
            assert len(chunks) == len(events)
            assert chunks[1].tool_calls[0]["function"]["arguments"] == '{"q":'
            assert observed == []
            return
        chunks = [chunk async for chunk in stream]

    final_response = chunks[-1]
    assert final_response.content == "Looking it up"
    assert chunks[1].tool_calls[0]["function"]["arguments"] == '{"q":'
    assert final_response.tool_calls == [
        {"id": "call_a", "type": "function", "function": {"name": "lookup", "arguments": '{"q":"rain"}'}},
        {"id": "call_b", "type": "function", "function": {"name": "record", "arguments": '{"n":2}'}},
    ]
    assert observed == [final_response.tool_calls]
