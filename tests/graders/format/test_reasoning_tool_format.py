# -*- coding: utf-8 -*-
"""Tests for the reasoning tool-call format grader."""

import pytest

from openjudge.graders.format.reasoning_tool_format import ReasoningToolCallFormatGrader


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    ["null", "true", "42", '"name arguments"', '["name", "arguments"]', "{}"],
)
async def test_invalid_tool_call_payload_scores_zero(payload: str) -> None:
    """Report invalid model output using the regular score and reason."""
    grader = ReasoningToolCallFormatGrader()

    result = await grader.aevaluate(response=f"<think>Need a tool</think><tool_call>{payload}</tool_call>")

    assert result.score == 0.0
    assert result.metadata["valid_tool_call_json"] is False
    assert result.reason == "Invalid JSON format in <tool_call> tags"


@pytest.mark.asyncio
async def test_valid_tool_call_payload_scores_one() -> None:
    """Keep accepting a tool-call object with both required fields."""
    grader = ReasoningToolCallFormatGrader()

    result = await grader.aevaluate(
        response='<think>Need a tool</think><tool_call>{"name": "lookup", "arguments": {}}</tool_call>',
    )

    assert result.score == 1.0
    assert result.metadata["valid_tool_call_json"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
async def test_non_finite_json_literal_in_tool_call_rejected(literal: str) -> None:
    """Reject RFC 8259 non-finite numeric literals inside tool-call JSON."""
    grader = ReasoningToolCallFormatGrader()

    result = await grader.aevaluate(
        response=f'<think>Compute</think><tool_call>{{"name": "calc", "arguments": {{"x": {literal}}}}}</tool_call>',
    )

    assert result.score == 0.0
    assert result.metadata["valid_tool_call_json"] is False
    assert result.reason == "Invalid JSON format in <tool_call> tags"


@pytest.mark.asyncio
@pytest.mark.parametrize("name_value", ['""', '"   "', "null", "123", '["lookup"]', '{"nested": "lookup"}'])
async def test_invalid_tool_call_name_rejected(name_value: str) -> None:
    """Require tool-call name to be a non-empty string."""
    grader = ReasoningToolCallFormatGrader()

    result = await grader.aevaluate(
        response=f'<think>Need a tool</think><tool_call>{{"name": {name_value}, "arguments": {{}}}}</tool_call>',
    )

    assert result.score == 0.0
    assert result.metadata["valid_tool_call_json"] is False
    assert result.reason == "Invalid JSON format in <tool_call> tags"


@pytest.mark.asyncio
async def test_tags_inside_think_do_not_leak_into_tool_calls() -> None:
    """Only extract tool calls outside <think>...</think>."""
    grader = ReasoningToolCallFormatGrader()

    result = await grader.aevaluate(
        response=(
            '<think>Example: <tool_call>{"name": "example", "arguments": {}}</tool_call></think>\n'
            '<tool_call>{"name": "real_tool", "arguments": {"q": "test"}}</tool_call>'
        ),
    )

    assert result.score == 1.0
    assert result.metadata["valid_format"] is True
    assert result.metadata["valid_tool_call_json"] is True
    assert result.metadata["tool_call_count"] == 1


@pytest.mark.asyncio
async def test_malformed_tool_call_inside_think_does_not_invalidate_valid_call() -> None:
    """A quoted non-JSON <tool_call> inside <think> must not reject a valid tool call after it."""
    grader = ReasoningToolCallFormatGrader()

    result = await grader.aevaluate(
        response=(
            "<think>Do not output <tool_call>raw text</tool_call></think>\n"
            '<tool_call>{"name": "real_tool", "arguments": {"q": "test"}}</tool_call>'
        ),
    )

    assert result.score == 1.0
    assert result.metadata["valid_format"] is True
    assert result.metadata["valid_tool_call_json"] is True
    assert result.metadata["tool_call_count"] == 1


@pytest.mark.asyncio
async def test_tool_call_mentioned_inside_think_with_valid_answer_passes() -> None:
    """Mentioning <tool_call> inside <think> must not reject a valid <think>+<answer> reply."""
    grader = ReasoningToolCallFormatGrader()

    result = await grader.aevaluate(
        response=(
            '<think>Could call <tool_call>{"name": "lookup", "arguments": {}}</tool_call>, '
            "but I already know.</think>\n"
            "<answer>42</answer>"
        ),
    )

    assert result.score == 1.0
    assert result.metadata["has_think_tag"] is True
    assert result.metadata["has_answer_tag"] is True
    assert result.metadata["has_tool_call_tag"] is False
    assert result.metadata["tool_call_count"] == 0
    assert result.metadata["valid_format"] is True


@pytest.mark.asyncio
async def test_duplicate_think_blocks_still_rejected() -> None:
    """Multiple <think> blocks must still fail format validation."""
    grader = ReasoningToolCallFormatGrader()

    result = await grader.aevaluate(
        response="<think>first</think>\n<think>second</think>\n<answer>42</answer>",
    )

    assert result.score == 0.0
    assert result.metadata["valid_format"] is False
