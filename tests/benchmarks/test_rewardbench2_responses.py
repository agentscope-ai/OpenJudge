"""Offline regression tests for the RewardBench2 cookbook judge responses."""

from typing import AsyncGenerator
from unittest.mock import AsyncMock, patch

import pytest
from openai.types.chat import ChatCompletionChunk

from cookbooks.grader_validation.rewardbench2 import (
    RewardBench2Analyzer,
    RewardBench2Grader,
)
from openjudge.graders.schema import GraderError, GraderScore
from openjudge.models.openai_chat_model import OpenAIChatModel
from openjudge.models.schema.oai.response import ChatResponse


async def judgment_chunks() -> AsyncGenerator[ChatCompletionChunk, None]:
    """Simulate provider deltas, including the terminal chunk without text."""
    for content in ("Math reasoning ", "[[B]]", None):
        yield ChatCompletionChunk(
            id="test",
            object="chat.completion.chunk",
            created=1,
            model="test-model",
            choices=[
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": content},
                    "finish_reason": "stop" if content is None else None,
                },
            ],
        )


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content,chosen_index,expected_score",
    [
        ("Math reasoning [[B]]", 1, 1.0),
        ([{"type": "text", "text": "Math reasoning "}, {"type": "text", "text": "[[B]]"}], 1, 1.0),
        ("stream", 1, 1.0),
        ("Math reasoning [[A]]", 1, 0.0),
        ("Math reasoning", 0, None),
        (TimeoutError("Judge timed out"), 1, None),
    ],
    ids=["text", "blocks", "stream", "wrong", "missing", "timeout"],
)
async def test_four_way_judgment(content, chosen_index, expected_score):
    """Score valid verdicts and exclude failed judgments from accuracy."""
    with patch("openjudge.models.openai_chat_model.AsyncOpenAI") as factory:
        model = OpenAIChatModel(model="test-model", api_key="test-key", stream=content == "stream")
        if content == "stream":
            factory.return_value.chat.completions.create = AsyncMock(return_value=judgment_chunks())
        elif isinstance(content, Exception):
            model.achat = AsyncMock(side_effect=content)
        else:
            model.achat = AsyncMock(return_value=ChatResponse(role="assistant", content=content))

        grader = RewardBench2Grader(model=model)
        with patch("cookbooks.grader_validation.rewardbench2.random.shuffle"):
            result = await grader.aevaluate(
                query="What is 2 + 2?",
                answers=["3", "4", "5", "6"],
                subset="math",
                chosen_indices=[chosen_index],
            )

    if expected_score is None:
        assert isinstance(result, GraderError)
    else:
        assert isinstance(result, GraderScore)
        assert result.score == expected_score
        letter = "B" if expected_score else "A"
        assert result.metadata["predicted_letter"] == letter
        assert result.reason == f"Math reasoning [[{letter}]]"

    metadata = RewardBench2Analyzer().analyze([{"subset": "math"}], [result]).metadata
    assert metadata["total_samples"] == 1
    assert metadata["valid_samples"] == int(expected_score is not None)
    assert metadata["correct_count"] == int(expected_score == 1.0)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ties_reads_text_ratings():
    """Preserve individual ratings when the judge returns plain text."""
    model = AsyncMock(spec=OpenAIChatModel)
    model.achat.side_effect = [ChatResponse(role="assistant", content=rating) for rating in ("10", "5", "2")]
    result = await RewardBench2Grader(model=model).aevaluate(
        query="What is 2 + 2?",
        answers=["4", "5", "6"],
        subset="ties",
        chosen_indices=[0],
    )
    assert result.metadata["ratings"] == [10, 5, 2]
    assert result.score == 1.0
