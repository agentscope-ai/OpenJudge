# -*- coding: utf-8 -*-
"""Send Pydantic response schemas through actual streaming SDK requests."""

import json

import httpx
import pytest
from openai import APIConnectionError, LengthFinishReasonError
from pydantic import BaseModel, Field, ValidationError

from openjudge.models import OpenAIChatModel

TRANSPORT_ERRORS = (APIConnectionError, httpx.ReadError)


class Verdict(BaseModel):
    """A structured judge verdict."""

    score: float = Field(ge=0, le=1)
    reason: str


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("model_name,format_type", [("gpt-4o", "json_schema"), ("qwen3", "json_object")])
async def test_streaming_structured_judge_request(model_name, format_type):
    """Native and compatibility formats both return a complete parsed judgment."""
    verdict = {"score": 0.75, "reason": "matches"}
    sent = []
    callbacks = []

    def complete(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        chunk = {"id": "fixture", "created": 1, "model": model_name, "object": "chat.completion.chunk"}
        chunks = [
            {
                **chunk,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": json.dumps(verdict)}, "finish_reason": None}
                ],
            },
            {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        body = "".join(f"data: {json.dumps(item)}\n\n" for item in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(complete)) as client:
        model = OpenAIChatModel(
            model=model_name,
            api_key="test-key",
            base_url="https://model.invalid/v1",
            client_args={"http_client": client},
        )
        stream = await model.achat(
            [{"role": "user", "content": "score this"}],
            structured_model=Verdict,
            stream=True,
            callback=callbacks.append,
        )
        replies = [reply async for reply in stream]

    assert replies[-1].parsed == verdict
    assert callbacks == [replies[-1]]
    assert sent[0]["stream"] is True
    response_format = sent[0]["response_format"]
    assert response_format["type"] == format_type
    if format_type == "json_schema":
        assert response_format["json_schema"]["schema"]["required"] == ["score", "reason"]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content,finish_reason,error",
    [
        ('{"score":9,"reason":"out of range"}', "stop", ValidationError),
        ('{"reason":"omitted"}', "stop", ValidationError),
        ('{"score":0.75,', "length", LengthFinishReasonError),
        ('{"score":0.75,"reason":"missing terminal chunk"}', None, ValueError),
        ('{"score":0.75,"reason":"disconnected"}', None, TRANSPORT_ERRORS),
    ],
)
async def test_native_stream_never_publishes_failed_validation(content, finish_reason, error):
    """Validate through the real SDK and keep failures out of the success callback."""
    chunk = {"id": "fixture", "created": 1, "model": "gpt-4o", "object": "chat.completion.chunk"}
    choices = [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}]
    events = [{**chunk, "choices": choices}]
    if finish_reason:
        events.append({**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
    callbacks = []

    class EventStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for event in events:
                yield f"data: {json.dumps(event)}\n\n".encode()
            if error is TRANSPORT_ERRORS:
                raise httpx.ReadError("provider disconnected")
            if finish_reason:
                yield b"data: [DONE]\n\n"

    def respond(request):
        return httpx.Response(200, stream=EventStream(), headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = OpenAIChatModel(
            model="gpt-4o",
            api_key="test-key",
            base_url="https://model.invalid/v1",
            client_args={"http_client": client},
        )
        stream = await model.achat(
            [{"role": "user", "content": "score this"}],
            structured_model=Verdict,
            stream=True,
            callback=callbacks.append,
        )
        with pytest.raises(error) as caught:
            async for reply in stream:
                assert not reply.parsed
        if error is TRANSPORT_ERRORS:
            cause = caught.value.__cause__ or caught.value
            assert "provider disconnected" in str(cause)
    assert callbacks == []
