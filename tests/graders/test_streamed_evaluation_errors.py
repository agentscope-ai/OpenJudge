# -*- coding: utf-8 -*-
"""Interrupted model streams must not count as scored evaluations."""

from unittest.mock import MagicMock

import pytest
from openai.types.chat import ChatCompletionChunk

from openjudge.graders.llm_grader import LLMGrader
from openjudge.graders.schema import GraderError, GraderScore
from openjudge.models import OpenAIChatModel
from openjudge.runner.grading_runner import GradingRunner


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("stream_state", ["interrupted", "empty", "completed"])
async def test_runner_only_scores_completed_model_streams(monkeypatch, stream_state):
    """Keep provider failures out of score aggregates while preserving valid results."""

    async def chunks():
        if stream_state == "empty":
            return
        content = '{"score": 0.75, "reason": "answer matched"}'
        yield ChatCompletionChunk(
            id="test",
            object="chat.completion.chunk",
            created=1,
            model="test-model",
            choices=[{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
        )
        if stream_state == "interrupted":
            raise ConnectionError("provider disconnected")
        yield ChatCompletionChunk(
            id="test",
            object="chat.completion.chunk",
            created=1,
            model="test-model",
            choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
        )

    async def create(**kwargs):
        return chunks()

    client = MagicMock()
    client.chat.completions.create = create
    monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
    model = OpenAIChatModel(model="test-model", api_key="test-key", stream=True)
    grader = LLMGrader(model=model, name="check", template="Evaluate this answer: {answer}")
    runner = GradingRunner({"check": grader}, show_progress=False)
    result = (await runner.arun([{"answer": "test answer"}]))["check"][0]

    if stream_state == "completed":
        assert isinstance(result, GraderScore)
        assert result.score == 0.75
    else:
        assert isinstance(result, GraderError)
        expected = (
            "provider disconnected" if stream_state == "interrupted" else "No choices found in the streamed response"
        )
        assert expected in result.error
