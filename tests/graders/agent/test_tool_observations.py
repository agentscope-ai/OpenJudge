# -*- coding: utf-8 -*-
"""Check that agent graders can use text parts in tool results."""

import pytest

from openjudge.graders.agent import (
    ObservationInformationGainGrader,
    ToolUsageEfficiencyGrader,
    TrajectoryStepEfficiencyGrader,
)
from openjudge.graders.agent.utils import extract_action_observation_pairs
from openjudge.models.schema.oai.message import ChatMessage

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "grader_type", [ObservationInformationGainGrader, ToolUsageEfficiencyGrader, TrajectoryStepEfficiencyGrader]
)
async def test_tool_text_parts_score_like_plain_text(grader_type: type) -> None:
    """A repeated observation remains redundant when split across text parts."""
    grader = grader_type()
    function = {"name": "weather", "arguments": "{}"}
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "a", "function": function}]},
        {"role": "tool", "tool_call_id": "a", "content": "Sunny in London"},
        {"role": "assistant", "tool_calls": [{"id": "b", "function": function}]},
        {"role": "tool", "tool_call_id": "b", "content": "Sunny in London"},
    ]
    expected = await grader.aevaluate(messages=messages)
    messages[-1] = ChatMessage(
        role="tool",
        tool_call_id="b",
        content=[{"type": "text", "text": "Sunny in Lon"}, {"type": "text", "text": "don"}],
    ).to_dict()

    result = await grader.aevaluate(messages=messages)

    assert result.score == expected.score
    assert result.metadata == expected.metadata


def test_function_observations_use_only_text_in_order() -> None:
    """Legacy calls without IDs use the same text extraction in FIFO order."""
    calls = [{"function": {"name": "weather"}}, {"function": {"name": "time"}}]
    messages = [
        {"role": "assistant", "tool_calls": calls},
        {"role": "function", "content": [{"type": "text", "text": "Sunny"}]},
        {"role": "function", "content": []},
    ]

    assert extract_action_observation_pairs(messages) == [(calls[0], "Sunny"), (calls[1], "")]
