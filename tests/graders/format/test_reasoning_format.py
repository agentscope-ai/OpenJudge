"""Tests for configurable reasoning and answer tags."""

import pytest

from openjudge.graders.format.reasoning_format import ReasoningFormatGrader


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "think,answer,expected",
    [
        ("think.v2", "answer.v2", 1.0),
        ("think-v2", "answer.v2", 0.0),
        ("think.v2", "answer-v2", 0.0),
    ],
)
async def test_tag_names_are_literal(think: str, answer: str, expected: float) -> None:
    """A period in either tag name must match only a period."""
    grader = ReasoningFormatGrader(think_token="think.v2", answer_token="answer.v2")
    response = f"<{think}>first\nsecond</{think}><{answer}>42</{answer}>"

    result = await grader.aevaluate(response=response)

    assert result.score == expected
    assert result.metadata["has_think_tag"] is (think == "think.v2")
    assert result.metadata["has_answer_tag"] is (answer == "answer.v2")
