# -*- coding: utf-8 -*-
"""Send Pydantic response schemas through actual streaming SDK requests."""

import json

import httpx
import pytest
from pydantic import BaseModel

from openjudge.models import OpenAIChatModel


class Verdict(BaseModel):
    """A structured judge verdict."""

    score: float
    reason: str


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("model_name,format_type", [("gpt-4o", "json_schema"), ("qwen3", "json_object")])
async def test_streaming_structured_judge_request(model_name, format_type):
    """Native and compatibility formats both return a complete parsed judgment."""
    verdict = {"score": 0.75, "reason": "matches"}
    sent = []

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
        stream = await model.achat([{"role": "user", "content": "score this"}], structured_model=Verdict, stream=True)
        replies = [reply async for reply in stream]

    assert replies[-1].parsed == verdict
    assert sent[0]["stream"] is True
    response_format = sent[0]["response_format"]
    assert response_format["type"] == format_type
    if format_type == "json_schema":
        assert response_format["json_schema"]["schema"]["required"] == ["score", "reason"]
