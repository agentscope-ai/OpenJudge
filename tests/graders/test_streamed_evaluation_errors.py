# -*- coding: utf-8 -*-
"""Interrupted model streams must not count as scored evaluations."""

import json

import httpx
import pytest

from openjudge.graders.llm_grader import LLMGrader
from openjudge.graders.schema import GraderError, GraderScore
from openjudge.models import OpenAIChatModel
from openjudge.runner.grading_runner import GradingRunner


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("stream_state", ["interrupted", "empty", "early_eof", "length", "completed"])
async def test_runner_only_scores_completed_model_streams(stream_state):
    """Keep provider failures out of score aggregates while preserving valid results."""

    chunk = {"id": "test", "object": "chat.completion.chunk", "created": 1, "model": "qwen3"}

    class EventStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            if stream_state == "empty":
                return
            content = '{"score": 0.75, "reason": "answer matched"}'
            choices = [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}]
            yield f"data: {json.dumps({**chunk, 'choices': choices})}\n\n".encode()
            if stream_state == "interrupted":
                raise httpx.ReadError("provider disconnected")
            if stream_state in {"length", "completed"}:
                reason = "stop" if stream_state == "completed" else "length"
                choices = [{"index": 0, "delta": {}, "finish_reason": reason}]
                yield f"data: {json.dumps({**chunk, 'choices': choices})}\n\n".encode()
                yield b"data: [DONE]\n\n"

    def respond(request):
        assert json.loads(request.content)["response_format"] == {"type": "json_object"}
        return httpx.Response(200, stream=EventStream(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = OpenAIChatModel(
            model="qwen3",
            api_key="test-key",
            stream=True,
            base_url="https://model.invalid/v1",
            client_args={"http_client": client},
        )
        grader = LLMGrader(model=model, name="check", template="Evaluate this answer: {answer}")
        runner = GradingRunner({"check": grader}, show_progress=False)
        result = (await runner.arun([{"answer": "test answer"}]))["check"][0]

    if stream_state == "completed":
        assert isinstance(result, GraderScore)
        assert result.score == 0.75
    else:
        assert isinstance(result, GraderError)
        expected = {
            "interrupted": ("provider disconnected", "Connection error."),
            "empty": ("No choices found in the streamed response",),
            "early_eof": ("did not finish successfully",),
            "length": ("did not finish successfully",),
        }[stream_state]
        assert any(message in result.error for message in expected), result.error
