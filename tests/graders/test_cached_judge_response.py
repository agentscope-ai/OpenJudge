# -*- coding: utf-8 -*-
"""Cached judge responses remain usable across evaluations."""

import pytest

from openjudge.graders.llm_grader import LLMGrader
from openjudge.models.base_chat_model import BaseChatModel
from openjudge.models.schema.oai.response import ChatResponse


class ReusingJudgeModel(BaseChatModel):
    """Return the same parsed response from a cache."""

    def __init__(self):
        super().__init__(model="fixture", stream=False)
        self.cached = ChatResponse(
            role="assistant", content="", parsed={"score": 0.75, "reason": "matches", "extra": "detail"}
        )

    async def achat(self, *args, **kwargs):
        """Supply the cached verdict."""
        return self.cached


@pytest.mark.unit
@pytest.mark.asyncio
async def test_reusing_parsed_response_preserves_the_verdict():
    """A cached score must be identical on subsequent evaluation calls."""
    model = ReusingJudgeModel()
    grader = LLMGrader(model=model, name="fixture", template="Score {answer}")
    first = await grader.aevaluate(answer="test")
    second = await grader.aevaluate(answer="test")
    assert first.score == second.score == 0.75
    assert first.reason == second.reason == "matches"
    assert model.cached.parsed == {"score": 0.75, "reason": "matches", "extra": "detail"}
