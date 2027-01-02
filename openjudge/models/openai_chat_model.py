# -*- coding: utf-8 -*-
"""OpenAI Client."""

import copy
import inspect
import os
import sys
from typing import Any, AsyncGenerator, Callable, Dict, Literal, Type

from loguru import logger
from openai import AsyncOpenAI
from pydantic import BaseModel

from openjudge.models.base_chat_model import TOOL_CHOICE_MODES, BaseChatModel
from openjudge.models.schema.oai.message import ChatMessage
from openjudge.models.schema.oai.response import ChatResponse
from openjudge.utils.utils import repair_and_load_json


async def _close_provider_stream(stream: Any) -> None:
    """Release the network stream across OpenAI and LiteLLM SDK versions."""
    close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
    if callable(close):
        try:
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception as error:
            logger.warning(f"Failed to close the chat stream: {error}")


def _format_audio_data_for_qwen_omni(messages: list[dict | ChatMessage]) -> list[dict]:
    """Qwen-omni uses OpenAI-compatible API but requires different audio
    data format than OpenAI with "data:;base64," prefix.
    Return copied messages, preserving audio URLs and existing data URIs.
    Refer to `Qwen-omni documentation
    <https://bailian.console.aliyun.com/?tab=doc#/doc/?type=model&url=2867839>`
    for more details.

    Args:
        messages (`list[dict]`):
            The list of message dictionaries from OpenAI formatter.
    """
    format_data = []
    for msg in messages:
        try:
            msg_copy = copy.deepcopy(msg)
            msg_dict = msg_copy.to_dict() if isinstance(msg_copy, ChatMessage) else msg_copy
            if isinstance(msg_dict.get("content"), list):
                for block in msg_dict["content"]:
                    if (
                        isinstance(block, dict)
                        and "input_audio" in block
                        and isinstance(block["input_audio"].get("data"), str)
                        and not block["input_audio"]["data"].startswith(("http", "data:"))
                    ):
                        block["input_audio"]["data"] = "data:;base64," + block["input_audio"]["data"]
            format_data.append(msg_dict)
        except Exception as e:
            logger.error(f"Failed to format audio data: {type(e).__name__}: {e}", exc_info=True)
            format_data.append(msg.to_dict() if isinstance(msg, ChatMessage) else msg)
    return format_data


def _merge_tool_call_deltas(calls: dict[int, dict[str, Any]], deltas: list[dict[str, Any]]) -> None:
    """Join streamed function names and arguments by tool call index."""
    for position, delta in enumerate(deltas):
        index = delta.get("index")
        call = calls.setdefault(
            position if index is None else index,
            {"type": "function", "function": {"name": "", "arguments": ""}},
        )
        if delta.get("id"):
            call["id"] = delta["id"]
        function = delta.get("function") or {}
        for field in ("name", "arguments"):
            call["function"][field] += function.get(field) or ""


def _validate_structured_object(parsed: Any, structured_model: Any) -> dict[str, Any]:
    """Ensure ``parsed`` is a JSON object and validate it against ``structured_model``."""
    if isinstance(parsed, BaseModel):
        parsed = parsed.model_dump()
    if not isinstance(parsed, dict):
        raise ValueError(
            f"Structured response must decode to a JSON object, got {type(parsed).__name__}.",
        )
    if isinstance(structured_model, type) and issubclass(structured_model, BaseModel):
        return structured_model.model_validate(parsed).model_dump()
    return parsed


def _parse_structured_content(content: Any, structured_model: Any) -> dict[str, Any]:
    """Decode and validate structured JSON output against ``structured_model``."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Structured response content is empty.")

    return _validate_structured_object(repair_and_load_json(content), structured_model)


def _single_stream_choice(choices: list[Any]) -> Any:
    """Return the sole choice 0 from a stream chunk or reject multi-choice streams."""
    if len(choices) > 1:
        raise ValueError("Streaming responses with multiple choices are not supported.")
    choice = choices[0]
    choice_index = getattr(choice, "index", 0)
    if choice_index not in (0, None):
        raise ValueError(
            f"Streaming responses with multiple choices are not supported (got choice index {choice_index}).",
        )
    return choice


def _update_stream_finish_reason(choice: Any, current_finish_reason: str | None) -> str | None:
    """Enforce terminal finish_reason invariants for a streamed choice chunk."""
    delta = getattr(choice, "delta", None)
    delta_content = getattr(delta, "content", None) if delta else None
    delta_tool_calls = getattr(delta, "tool_calls", None) if delta else None
    delta_function_call = getattr(delta, "function_call", None) if delta else None
    delta_refusal = getattr(delta, "refusal", None) if delta else None
    if current_finish_reason is not None and (
        delta_content or delta_tool_calls or delta_function_call or delta_refusal
    ):
        raise ValueError(f"Received streamed delta after finish_reason '{current_finish_reason}'.")

    choice_finish_reason = getattr(choice, "finish_reason", None)
    if choice_finish_reason is not None:
        if not isinstance(choice_finish_reason, str) or not choice_finish_reason:
            raise ValueError("Invalid finish_reason in streamed response.")
        if current_finish_reason is not None and current_finish_reason != choice_finish_reason:
            raise ValueError(
                f"Conflicting finish_reason in streamed response: "
                f"{current_finish_reason!r} vs {choice_finish_reason!r}.",
            )
        return choice_finish_reason
    return current_finish_reason


class OpenAIChatModel(BaseChatModel):
    """The OpenAI chat model class, following AgentScope implementation."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        stream: bool = False,
        reasoning_effort: Literal["low", "medium", "high"] | None = None,
        organization: str | None = None,
        client_args: Dict[str, Any] | None = None,
        max_retries: int | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the openai client.

        Args:
            model: The name of the model to use in OpenAI API.
            api_key: The API key for OpenAI API. If not specified, it will
                be read from the environment variable `OPENAI_API_KEY`.
            base_url: The base URL for OpenAI API. If not specified, it will
                be read from the environment variable `OPENAI_BASE_URL`.
            stream: Whether to use streaming output or not.
            reasoning_effort: Reasoning effort, supported for o3, o4, etc.
            organization: The organization ID for OpenAI API. If not specified, it will
                be read from the environment variable `OPENAI_ORGANIZATION`.
            client_args: The extra keyword arguments to initialize the OpenAI client.
            kwargs: The extra keyword arguments used in OpenAI API generation,
                e.g. `temperature`, `seed`.
        """
        super().__init__(model=model, stream=stream)
        self.reasoning_effort = reasoning_effort
        self.kwargs = kwargs or {}

        # Initialize client
        client_args = dict(client_args or {})
        if api_key:
            client_args["api_key"] = api_key
        else:
            client_args.setdefault("api_key", os.getenv("OPENAI_API_KEY"))

        if base_url:
            client_args["base_url"] = base_url
        else:
            client_args.setdefault("base_url", os.getenv("OPENAI_BASE_URL"))

        if organization:
            client_args["organization"] = organization
        if max_retries is not None:
            client_args["max_retries"] = max_retries

        if timeout is not None:
            client_args["timeout"] = timeout

        self.client = AsyncOpenAI(**client_args)

    @staticmethod
    def _normalize_and_validate_messages(
        messages: list[dict | ChatMessage],
        provider_name: str,
    ) -> list[dict]:
        """Convert ``ChatMessage`` objects and validate OpenAI message shape."""
        if not isinstance(messages, list):
            raise ValueError(
                f"{provider_name} `messages` field expected type `list`, " f"got `{type(messages)}` instead.",
            )

        normalized_messages = [msg.to_dict() if isinstance(msg, ChatMessage) else msg for msg in messages]

        def _is_valid_message(msg: dict) -> bool:
            if not isinstance(msg, dict) or "role" not in msg:
                return False
            role = msg["role"]
            if role == "assistant" and ("tool_calls" in msg or "function_call" in msg):
                return True
            if role == "tool":
                return "tool_call_id" in msg and "content" in msg
            return "content" in msg

        if not all(_is_valid_message(msg) for msg in normalized_messages):
            raise ValueError(
                "Invalid message format. Each message must have 'role' and appropriate fields. "
                "User/system messages need 'content'. Tool messages need 'tool_call_id' and 'content'. "
                "Assistant messages with 'tool_calls' or 'function_call' don't require 'content'.",
            )

        return normalized_messages

    def _format_tool_choice(self, choice: str, tools: list[dict] | None) -> str | dict[str, Any]:
        """Validate and encode the public tool choice for Chat Completions."""
        self._validate_tool_choice(choice, tools)
        choice = choice.strip()
        if choice in TOOL_CHOICE_MODES:
            return "required" if choice == "any" else choice
        return {"type": "function", "function": {"name": choice}}

    async def achat(
        self,
        messages: list[dict | ChatMessage],
        tools: list[dict] | None = None,
        tool_choice: Literal["auto", "none", "any", "required"] | str | None = None,
        structured_model: Type[BaseModel] | None = None,
        callback: Callable | None = None,
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Get the response from OpenAI chat completions API by the given
        arguments.

        Args:
            messages (`list[dict]`):
                A list of dictionaries, where `role` and `content` fields are
                required, and `name` field is optional.
            tools (`list[dict]`, default `None`):
                The tools JSON schemas that the model can use.
            tool_choice (`Literal["auto", "none", "any", "required"] | str \
            | None`, default `None`):
                Controls which (if any) tool is called by the model.
                 Can be "auto", "none", "any", "required", or specific tool
                 name. For more details, please refer to
                 https://platform.openai.com/docs/api-reference/responses/create#responses_create-tool_choice
            structured_model (`Type[BaseModel] | None`, default `None`):
                A Pydantic BaseModel class that defines the expected structure
                for the model's output. When provided, the model will be forced
                to return data that conforms to this schema by automatically
                converting the BaseModel to a tool function and setting
                `tool_choice` to enforce its usage. This enables structured
                output generation.

                .. note:: When `structured_model` is specified,
                    both `tools` and `tool_choice` parameters are ignored,
                    and the model will only perform structured output
                    generation without calling any other tools.
            callback (`Callable | None`, default `None`):
                A callback function that will be called with the response to
                process metadata. Only applicable for non-streaming responses.
            **kwargs (`Any`):
                The keyword arguments for OpenAI chat completions API,
                e.g. `temperature`, `max_tokens`, `top_p`, etc. Please
                refer to the OpenAI API documentation for more details.

        Returns:
            `ChatResponse | AsyncGenerator[ChatResponse, None]`:
                The response from the OpenAI chat completions API.
        """

        messages = self._normalize_and_validate_messages(messages, "OpenAI")

        # Qwen-omni requires different base64 audio format from openai
        if "omni" in self.model.lower():
            messages = _format_audio_data_for_qwen_omni(messages)

        kwargs = {
            "model": self.model,
            "messages": messages,
            "stream": self.stream,
            **self.kwargs,
            **kwargs,
        }
        stream = kwargs["stream"]
        if self.reasoning_effort and "reasoning_effort" not in kwargs:
            kwargs["reasoning_effort"] = self.reasoning_effort

        # Handle enable_thinking parameter for DashScope/Qwen models
        # For non-streaming calls with qwen/pai-judge models, default enable_thinking to
        # False unless the caller has already set it explicitly via extra_body.

        if not stream and ("qwen" in self.model.lower() or "pai-judge" in self.model.lower()):
            extra_body = kwargs.get("extra_body")
            if extra_body is None:
                extra_body = {}
            if "enable_thinking" not in extra_body:
                kwargs["extra_body"] = {**extra_body, "enable_thinking": False}

        # Add tools and tool_choice to kwargs if provided
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = self._format_tool_choice(tool_choice, tools)

        if structured_model:
            if tools or tool_choice:
                logger.warning(
                    "structured_model is provided. Both 'tools' and "
                    "'tool_choice' parameters will be overridden and "
                    "ignored. The model will only perform structured output "
                    "generation without calling any other tools.",
                )

            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)

            # Use simple json_object format for models that don't support complex JSON schema
            # deepseek rejects response_format {"type": "json_schema"} with HTTP 400
            # ("This response_format type is unavailable now"); only json_object works.
            response_format: Any = structured_model
            if (
                "qwen" in self.model.lower()
                or "gemini" in self.model.lower()
                or "pai-judge" in self.model.lower()
                or "deepseek" in self.model.lower()
            ):
                logger.info(
                    f"Model '{self.model}' detected: Automatically switching to "
                    "'json_object' response_format for compatibility"
                )
                response_format = {"type": "json_object"}

            kwargs["response_format"] = response_format

            if not stream:
                kwargs.pop("stream", None)
                response = await self.client.chat.completions.parse(**kwargs)
            elif isinstance(response_format, type) and issubclass(response_format, BaseModel):
                kwargs.pop("stream", None)
                return self._handle_structured_stream(kwargs, structured_model, callback)
            else:
                response = await self.client.chat.completions.create(**kwargs)
        else:
            response = await self.client.chat.completions.create(**kwargs)

        if stream:
            return self._handle_streaming_response(response, structured_model, callback)

        # Non-streaming response
        return self._handle_non_streaming_response(response, structured_model, callback)

    async def _handle_structured_stream(
        self,
        request: Dict[str, Any],
        structured_model: Type[BaseModel],
        callback: Callable | None,
    ) -> AsyncGenerator[ChatResponse, None]:
        manager = self.client.chat.completions.stream(**request)
        role = "assistant"
        finish_reason: str | None = None
        entered = False
        try:
            # Explicit lifecycle management keeps __aexit__ errors from masking stream failures.
            stream = await manager.__aenter__()  # pylint: disable=unnecessary-dunder-call
            entered = True
            async for event in stream:
                if event.type == "chunk" and event.chunk.choices:
                    choice = _single_stream_choice(event.chunk.choices)
                    finish_reason = _update_stream_finish_reason(choice, finish_reason)
                    delta = getattr(choice, "delta", None)
                    if delta is not None:
                        role = delta.role or role
                        data = delta.model_dump()
                        data["role"] = role
                        yield ChatResponse(**data)

            completion = await stream.get_final_completion()
        finally:
            if entered:
                try:
                    await manager.__aexit__(*sys.exc_info())  # pylint: disable=unnecessary-dunder-call
                except Exception as error:
                    logger.warning(f"Failed to close the structured chat stream: {error}")
            else:
                await _close_provider_stream(manager)

        if not completion.choices:
            raise ValueError("No choices found in the structured response stream.")
        choice = _single_stream_choice(completion.choices)
        if finish_reason is not None and choice.finish_reason != finish_reason:
            raise ValueError(
                f"Conflicting finish_reason in streamed response: " f"{finish_reason!r} vs {choice.finish_reason!r}.",
            )
        if choice.finish_reason != "stop" or choice.message.parsed is None:
            raise ValueError("Structured response stream did not finish with a validated response.")
        yield self._handle_non_streaming_response(completion, structured_model, callback)

    def _handle_non_streaming_response(
        self,
        response: Any,
        structured_model: Type[BaseModel] | None = None,
        callback: Callable | None = None,
    ) -> ChatResponse:
        """Extract content blocks from an OpenAI chat completion response.

        Args:
            response: OpenAI ChatCompletion object to parse.
            structured_model: A Pydantic BaseModel class that defines the expected
                structure for the model's output.
            callback: Optional callback function to process the response.

        Returns:
            A ChatResponse object containing the content blocks.

        Note:
            If `structured_model` is not `None`, the expected structured output
            will be stored in the `parsed` field of the `ChatResponse`.
        """

        if response.choices:
            choice = response.choices[0]
            message = choice.message
            # The SDK's parsed model is serialized explicitly below.
            message_data = (
                message.model_dump(exclude={"parsed"})
                if structured_model and isinstance(message, BaseModel)
                else message.model_dump()
            )
            # Ensure parsed field is present and is a dict
            message_data.setdefault("parsed", {})
            parsed_response = ChatResponse(**message_data)

            if structured_model:
                sdk_parsed = getattr(choice.message, "parsed", None)
                if sdk_parsed is not None:
                    parsed_response.parsed = _validate_structured_object(sdk_parsed, structured_model)
                else:
                    parsed_response.parsed = _parse_structured_content(choice.message.content, structured_model)
        else:
            raise ValueError("No choices found in the response.")

        # If callback is a function, call it with the response
        if callback and callable(callback):
            try:
                callback_result = callback(parsed_response)
                if isinstance(callback_result, dict):
                    parsed_response.parsed = parsed_response.parsed or {}
                    parsed_response.parsed.update(callback_result)
            except Exception as e:
                # Log the exception but don't fail the entire operation
                logger.warning(
                    f"Callback function raised an exception: {type(e).__name__}: {e}",
                    exc_info=True,
                )

        return parsed_response

    # pylint: disable=too-many-statements
    async def _handle_streaming_response(
        self,
        response: Any,
        structured_model: Type[BaseModel] | None = None,
        callback: Callable | None = None,
    ) -> AsyncGenerator[ChatResponse, None]:
        """Handle streaming response from OpenAI API.

        Args:
            response: Async generator of ChatCompletion chunks or stream manager
            structured_model: Pydantic model for parsing structured output
            callback: Callback function to process the final response

        Yields:
            ChatResponse: Each chunk as ChatResponse object
        """
        full_content = ""
        tool_calls: dict[int, dict[str, Any]] = {}
        stream_exhausted = False
        finish_reason: str | None = None
        last_chunk = None
        role = "assistant"  # Default role for responses

        # Handle different types of streaming responses
        # Some models return AsyncChatCompletionStreamManager, others return async generators
        stream = response
        try:
            if not hasattr(response, "__aiter__"):
                # If response is not directly iterable, try to get the stream
                # This handles cases like AsyncChatCompletionStreamManager
                if hasattr(response, "__stream__"):
                    stream = response.__stream__()
                elif callable(getattr(response, "stream", None)):
                    stream = response.stream()
                elif callable(getattr(response, "__aiter__", None)):
                    stream = response
                else:
                    # Last resort - try to treat it as a regular async iterable
                    stream = response

            async for chunk in stream:
                if not chunk.choices:
                    continue

                choice = _single_stream_choice(chunk.choices)
                finish_reason = _update_stream_finish_reason(choice, finish_reason)
                delta = getattr(choice, "delta", None)

                if delta:
                    # Get role from first chunk if available
                    if getattr(delta, "role", None):
                        role = delta.role

                    # Accumulate content
                    if getattr(delta, "content", None):
                        full_content += delta.content

                    # Create ChatResponse from chunk with proper role
                    chunk_data = delta.model_dump()
                    _merge_tool_call_deltas(tool_calls, chunk_data.get("tool_calls") or [])
                    chunk_data["role"] = role  # Ensure role is always set
                    chunk_response = ChatResponse(**chunk_data)
                    yield chunk_response
                    last_chunk = chunk
            stream_exhausted = True
        except Exception as e:
            logger.warning(f"Error during streaming: {e}")
            raise
        finally:
            await _close_provider_stream(stream)
            if stream is not response:
                await _close_provider_stream(response)

        if tool_calls and (not stream_exhausted or finish_reason not in {"tool_calls", "stop"}):
            raise ValueError("Tool-call stream did not finish successfully.")

        # Process final chunk with accumulated content and parsed data
        if last_chunk:
            # Create a final response with complete content
            final_choice = last_chunk.choices[0] if last_chunk.choices else None
            delta = getattr(final_choice, "delta", None) if final_choice else None
            if delta:
                final_data = delta.model_dump()
                final_data["content"] = full_content
                final_data["role"] = role
                if tool_calls:
                    final_data["tool_calls"] = [tool_calls[index] for index in sorted(tool_calls)]
                final_response = ChatResponse(**final_data)

                # Parse structured output if needed
                if structured_model:
                    if finish_reason != "stop":
                        raise ValueError("Structured response stream did not finish successfully.")
                    try:
                        final_response.parsed = _parse_structured_content(full_content, structured_model)
                    except Exception as e:
                        logger.warning(f"Failed to parse structured output from streamed response: {e}")
                        raise

                # Apply callback if provided
                if callback and callable(callback):
                    try:
                        callback_result = callback(final_response)
                        if isinstance(callback_result, dict):
                            final_response.parsed = final_response.parsed or {}
                            final_response.parsed.update(callback_result)
                    except Exception as e:
                        logger.warning(
                            f"Callback function raised an exception: {type(e).__name__}: {e}",
                            exc_info=True,
                        )

                yield final_response
        else:
            raise ValueError("No choices found in the streamed response.")
