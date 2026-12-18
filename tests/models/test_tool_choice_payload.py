# -*- coding: utf-8 -*-
"""Verify the tool selection sent to the chat provider."""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from openai.types.chat import ChatCompletion

from openjudge.models import LiteLLMChatModel, OpenAIChatModel


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "litellm"])
@pytest.mark.parametrize(
    "choice,expected",
    [
        ("lookup", {"type": "function", "function": {"name": "lookup"}}),
        ("any", "required"),
        ("auto", "auto"),
        ("none", "none"),
        ("required", "required"),
    ],
)
async def test_achat_serializes_tool_choice(monkeypatch, provider, choice, expected):
    """Use a named function object or a supported Chat Completions mode."""
    completion = ChatCompletion(
        id="test",
        object="chat.completion",
        created=1,
        model="test-model",
        choices=[{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
    )
    create = AsyncMock(return_value=completion)
    if provider == "openai":
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
        model = OpenAIChatModel(model="test-model", api_key="test-key")
    else:
        lite_client = SimpleNamespace(acompletion=create)
        monkeypatch.setitem(sys.modules, "litellm", lite_client)
        model = LiteLLMChatModel(model="openai/test-model", api_key="test-key")

    await model.achat(
        messages=[{"role": "user", "content": "Find the answer."}],
        tools=[{"type": "function", "function": {"name": "lookup"}}],
        tool_choice=choice,
    )
    assert create.call_args.kwargs["tool_choice"] == expected
