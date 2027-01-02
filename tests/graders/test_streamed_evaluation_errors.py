# -*- coding: utf-8 -*-
"""Interrupted model streams must not count as scored evaluations."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai.types.chat import ChatCompletionChunk
from pydantic import BaseModel, Field, ValidationError

from openjudge.graders.llm_grader import LLMGrader
from openjudge.graders.schema import GraderError, GraderScore
from openjudge.models import LiteLLMChatModel, OpenAIChatModel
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


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content,expected_error",
    [
        ('{"score": NaN, "reason": "non-finite"}', "Failed to decode JSON string"),
        ('{"score": Infinity, "reason": "non-finite"}', "Failed to decode JSON string"),
        ("I cannot evaluate this answer.", "Failed to decode JSON string"),
        ("   ", "Structured response content is empty"),
        ("[]", "must decode to a JSON object"),
        ('"ok"', "must decode to a JSON object"),
        ("42", "must decode to a JSON object"),
        ("null", "must decode to a JSON object"),
        ("{}", "validation error"),
        ('{"reason": "missing score"}', "validation error"),
    ],
    ids=[
        "nan",
        "infinity",
        "plain_text",
        "whitespace",
        "list_json",
        "string_json",
        "int_json",
        "null_json",
        "empty_object",
        "missing_score",
    ],
)
async def test_runner_reports_invalid_structured_stream_as_error(content, expected_error):
    """Malformed, non-object, blank, or schema-invalid structured streams must fail instead of scoring 0."""
    chunk = {"id": "test", "object": "chat.completion.chunk", "created": 1, "model": "qwen3"}
    events = [
        {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}]},
        {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
    callbacks = []

    def respond(_request):
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = OpenAIChatModel(
            model="qwen3",
            api_key="test-key",
            stream=True,
            base_url="https://model.invalid/v1",
            client_args={"http_client": client},
        )
        grader = LLMGrader(
            model=model,
            name="check",
            template="Evaluate this answer: {answer}",
            callback=callbacks.append,
        )
        runner = GradingRunner({"check": grader}, show_progress=False)
        result = (await runner.arun([{"answer": "test answer"}]))["check"][0]

    assert isinstance(result, GraderError)
    assert expected_error in result.error.lower() or expected_error in result.error
    assert callbacks == []


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "content,expected_exc",
    [
        ("", ValueError),
        ("[]", ValueError),
        ('{"score": 9, "reason": "out of range"}', ValidationError),
        ('{"reason": "missing score"}', ValidationError),
    ],
    ids=["empty", "non_object", "out_of_range", "missing_field"],
)
async def test_compat_structured_output_validates_schema_in_both_modes(stream, content, expected_exc):
    """Compatibility json_object models must validate structured_model in both streaming and non-streaming modes."""

    class BoundedVerdict(BaseModel):
        score: float = Field(ge=0, le=1)
        reason: str

    callbacks = []

    def respond(_request):
        common = {"id": "test", "created": 1, "model": "qwen3"}
        if stream:
            events = [
                {
                    **common,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}
                    ],
                },
                {
                    **common,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ]
            body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                **common,
                "object": "chat.completion",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = OpenAIChatModel(
            model="qwen3",
            api_key="test-key",
            stream=stream,
            base_url="https://model.invalid/v1",
            client_args={"http_client": client},
        )
        with pytest.raises(expected_exc):
            response = await model.achat(
                messages=[{"role": "user", "content": "score this"}],
                structured_model=BoundedVerdict,
                callback=callbacks.append,
            )
            if stream:
                _ = [reply async for reply in response]

    assert callbacks == []


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "content,expected_exc",
    [
        ('{"score": NaN, "reason": "bad"}', ValueError),
        ('{"score": 9, "reason": "out of range"}', ValidationError),
        ("", ValueError),
    ],
    ids=["nan", "out_of_range", "empty"],
)
async def test_litellm_structured_output_validates_in_both_modes(monkeypatch, stream, content, expected_exc):
    """LiteLLM structured calls must validate payloads and skip callbacks on failure."""

    class BoundedVerdict(BaseModel):
        score: float = Field(ge=0, le=1)
        reason: str

    async def provider_stream():
        yield ChatCompletionChunk(
            id="test",
            object="chat.completion.chunk",
            created=1,
            model="openai/gpt-4o",
            choices=[{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
        )
        yield ChatCompletionChunk(
            id="test",
            object="chat.completion.chunk",
            created=1,
            model="openai/gpt-4o",
            choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
        )

    non_stream_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    role="assistant",
                    content=content,
                    model_dump=lambda: {"role": "assistant", "content": content},
                ),
            )
        ]
    )

    async def acompletion(**_kwargs):
        return provider_stream() if stream else non_stream_resp

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=acompletion))
    callbacks = []
    model = LiteLLMChatModel(model="openai/gpt-4o", api_key="test-key", stream=stream)

    with pytest.raises(expected_exc):
        response = await model.achat(
            messages=[{"role": "user", "content": "score this"}],
            structured_model=BoundedVerdict,
            callback=callbacks.append,
        )
        if stream:
            _ = [reply async for reply in response]
    assert callbacks == []


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("tail_kind", ["empty_delta_after_stop", "null_delta_with_stop"])
async def test_stream_preserves_finish_reason_across_trailing_chunks(monkeypatch, tail_kind):
    """Trailing usage chunks or delta-less terminal chunks must not drop finish_reason."""
    content = '{"score": 0.75, "reason": "answer matched"}'

    if tail_kind == "empty_delta_after_stop":
        chunks = [
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            ),
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[{"index": 0, "delta": {}, "finish_reason": None}],
            ),
        ]
    else:
        chunks = [
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
            ),
            SimpleNamespace(choices=[SimpleNamespace(index=0, delta=None, finish_reason="stop")]),
        ]

    async def provider_stream():
        for item in chunks:
            yield item

    create = AsyncMock(return_value=provider_stream())
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
    model = OpenAIChatModel(model="qwen3", api_key="test-key", stream=True)
    grader = LLMGrader(model=model, name="check", template="Evaluate this answer: {answer}")
    runner = GradingRunner({"check": grader}, show_progress=False)
    result = (await runner.arun([{"answer": "test answer"}]))["check"][0]

    assert isinstance(result, GraderScore)
    assert result.score == 0.75
    assert result.reason == "answer matched"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,expected_msg",
    [
        ("empty_finish_reason", "Invalid finish_reason"),
        ("conflicting_finish_reason", "Conflicting finish_reason"),
        ("content_after_stop", "Received streamed delta after finish_reason"),
        ("tool_call_after_stop", "Received streamed delta after finish_reason"),
        ("multiple_choices_in_chunk", "multiple choices are not supported"),
        ("nonzero_choice_index", "multiple choices are not supported"),
    ],
)
async def test_stream_rejects_malformed_terminal_states_and_multi_choice(monkeypatch, case, expected_msg):
    """Malformed finish transitions, post-terminal deltas, and multi-choice streams must raise."""
    valid_json = '{"score": 0.75, "reason": "ok"}'

    if case == "empty_finish_reason":
        chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        index=0,
                        delta=SimpleNamespace(
                            role="assistant",
                            content=valid_json,
                            tool_calls=None,
                            function_call=None,
                            refusal=None,
                            model_dump=lambda: {"role": "assistant", "content": valid_json},
                        ),
                        finish_reason="",
                    )
                ]
            ),
        ]
    elif case == "conflicting_finish_reason":
        chunks = [
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[{"index": 0, "delta": {"role": "assistant", "content": valid_json}, "finish_reason": "stop"}],
            ),
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[{"index": 0, "delta": {}, "finish_reason": "length"}],
            ),
        ]
    elif case == "content_after_stop":
        chunks = [
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[{"index": 0, "delta": {"role": "assistant", "content": valid_json}, "finish_reason": "stop"}],
            ),
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[{"index": 0, "delta": {"content": " trailing"}, "finish_reason": None}],
            ),
        ]
    elif case == "tool_call_after_stop":
        chunks = [
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[{"index": 0, "delta": {"role": "assistant", "content": valid_json}, "finish_reason": "stop"}],
            ),
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "f", "arguments": "{}"},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            ),
        ]
    elif case == "multiple_choices_in_chunk":
        chunks = [
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[
                    {"index": 0, "delta": {"role": "assistant", "content": valid_json}, "finish_reason": "stop"},
                    {"index": 1, "delta": {"role": "assistant", "content": valid_json}, "finish_reason": "stop"},
                ],
            ),
        ]
    else:
        chunks = [
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[{"index": 0, "delta": {"role": "assistant", "content": valid_json}, "finish_reason": None}],
            ),
            ChatCompletionChunk(
                id="test",
                object="chat.completion.chunk",
                created=1,
                model="qwen3",
                choices=[{"index": 1, "delta": {"role": "assistant", "content": "other"}, "finish_reason": "stop"}],
            ),
        ]

    async def provider_stream():
        for item in chunks:
            yield item

    create = AsyncMock(return_value=provider_stream())
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
    model = OpenAIChatModel(model="qwen3", api_key="test-key", stream=True)
    grader = LLMGrader(model=model, name="check", template="Evaluate this answer: {answer}")
    runner = GradingRunner({"check": grader}, show_progress=False)
    result = (await runner.arun([{"answer": "test answer"}]))["check"][0]

    assert isinstance(result, GraderError)
    assert expected_msg in result.error


@pytest.mark.unit
@pytest.mark.asyncio
async def test_native_structured_stream_handles_null_delta_and_rejects_multi_choice(monkeypatch):
    """Native structured streaming skips delta-less chunk events and rejects multi-choice chunks."""

    class Verdict(BaseModel):
        score: float = Field(ge=0, le=1)
        reason: str

    class FakeStreamContext:
        def __init__(self, events, final_completion=None):
            self._events = events
            self._final_completion = final_completion

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def __aiter__(self):
            async def _gen():
                for event in self._events:
                    yield event

            return _gen()

        async def get_final_completion(self):
            return self._final_completion

    # Case 1: delta=None event is safely skipped and final validated completion is yielded
    final_completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    role="assistant",
                    content='{"score": 0.8, "reason": "ok"}',
                    parsed=Verdict(score=0.8, reason="ok"),
                    model_dump=lambda: {"role": "assistant", "content": '{"score": 0.8, "reason": "ok"}'},
                ),
            )
        ]
    )
    ok_ctx = FakeStreamContext(
        events=[SimpleNamespace(type="chunk", chunk=SimpleNamespace(choices=[SimpleNamespace(index=0, delta=None)]))],
        final_completion=final_completion,
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(stream=lambda **_kwargs: ok_ctx)))
    monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
    model = OpenAIChatModel(model="gpt-4o", api_key="test-key", stream=True)
    stream = await model.achat(messages=[{"role": "user", "content": "score"}], structured_model=Verdict)
    replies = [reply async for reply in stream]
    assert replies[-1].parsed == {"score": 0.8, "reason": "ok"}

    # Case 2: multi-choice chunk raises ValueError
    bad_ctx = FakeStreamContext(
        events=[
            SimpleNamespace(
                type="chunk",
                chunk=SimpleNamespace(
                    choices=[
                        SimpleNamespace(index=0, delta=None),
                        SimpleNamespace(index=1, delta=None),
                    ]
                ),
            )
        ]
    )
    client.chat.completions.stream = lambda **_kwargs: bad_ctx
    stream = await model.achat(messages=[{"role": "user", "content": "score"}], structured_model=Verdict)
    with pytest.raises(ValueError, match="multiple choices are not supported"):
        _ = [reply async for reply in stream]

    # Case 3: post-terminal delta in native structured stream raises ValueError
    post_terminal_ctx = FakeStreamContext(
        events=[
            SimpleNamespace(
                type="chunk",
                chunk=SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            index=0,
                            delta=SimpleNamespace(
                                role="assistant",
                                content='{"score": 0.8, "reason": "ok"}',
                                tool_calls=None,
                                function_call=None,
                                refusal=None,
                                model_dump=lambda: {"role": "assistant", "content": '{"score": 0.8, "reason": "ok"}'},
                            ),
                            finish_reason="stop",
                        )
                    ]
                ),
            ),
            SimpleNamespace(
                type="chunk",
                chunk=SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            index=0,
                            delta=SimpleNamespace(
                                role=None,
                                content=" trailing",
                                tool_calls=None,
                                function_call=None,
                                refusal=None,
                                model_dump=lambda: {"content": " trailing"},
                            ),
                            finish_reason=None,
                        )
                    ]
                ),
            ),
        ],
        final_completion=final_completion,
    )
    client.chat.completions.stream = lambda **_kwargs: post_terminal_ctx
    stream = await model.achat(messages=[{"role": "user", "content": "score"}], structured_model=Verdict)
    with pytest.raises(ValueError, match="Received streamed delta after finish_reason"):
        _ = [reply async for reply in stream]

    # Case 4: multi-choice final completion in native structured stream raises ValueError
    multi_final_ctx = FakeStreamContext(
        events=[],
        final_completion=SimpleNamespace(
            choices=[
                SimpleNamespace(index=0, finish_reason="stop", message=final_completion.choices[0].message),
                SimpleNamespace(index=1, finish_reason="stop", message=final_completion.choices[0].message),
            ]
        ),
    )
    client.chat.completions.stream = lambda **_kwargs: multi_final_ctx
    stream = await model.achat(messages=[{"role": "user", "content": "score"}], structured_model=Verdict)
    with pytest.raises(ValueError, match="multiple choices are not supported"):
        _ = [reply async for reply in stream]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_parsed",
    [
        {},
        {"reason": "missing score"},
        {"score": 9.0, "reason": "out of range"},
    ],
    ids=["empty_dict", "missing_field", "out_of_range"],
)
async def test_non_streaming_validates_prepopulated_parsed_dict_before_callback(monkeypatch, raw_parsed):
    """Non-streaming responses with a prepopulated invalid parsed dict must fail validation without callback."""

    class BoundedVerdict(BaseModel):
        score: float = Field(ge=0, le=1)
        reason: str

    completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    role="assistant",
                    content=json.dumps(raw_parsed),
                    parsed=raw_parsed,
                    model_dump=lambda **_kw: {"role": "assistant", "content": json.dumps(raw_parsed)},
                ),
            )
        ]
    )
    parse = AsyncMock(return_value=completion)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    monkeypatch.setattr("openjudge.models.openai_chat_model.AsyncOpenAI", lambda **_: client)
    callbacks = []
    model = OpenAIChatModel(model="gpt-4o", api_key="test-key", stream=False)

    with pytest.raises(ValidationError):
        await model.achat(
            messages=[{"role": "user", "content": "score"}],
            structured_model=BoundedVerdict,
            callback=callbacks.append,
        )
    assert callbacks == []
