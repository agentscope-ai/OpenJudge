# -*- coding: utf-8 -*-
"""Offline tests for query-specific rubric generation."""

from unittest.mock import AsyncMock

import pytest

from openjudge.generator.iterative_rubric.query_rubric_generator import (
    QuerySpecificRubricGenerator,
)
from openjudge.models.openai_chat_model import OpenAIChatModel
from openjudge.models.schema.oai.response import ChatResponse


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "evaluation, scores, valid",
    [
        pytest.param(TimeoutError(), [], False, id="timeout"),
        pytest.param(ChatResponse(role="assistant", parsed={"reason": "unknown"}), [], False, id="missing-score"),
        pytest.param(ChatResponse(role="assistant", parsed={"score": 0}), [0], True, id="minimum"),
        pytest.param(ChatResponse(role="assistant", parsed={"score": 2}), [2], False, id="mismatch"),
    ],
)
async def test_pointwise_minimum_label(evaluation, scores, valid):
    """Only a real minimum score can validate a minimum label."""
    model = OpenAIChatModel(model="test", api_key="test")
    rubrics = ChatResponse(role="assistant", parsed={"rubrics": ["criterion"]})
    model.achat = AsyncMock(side_effect=[rubrics, evaluation, rubrics])
    generator = QuerySpecificRubricGenerator(model, max_epochs=1, min_score=0, max_score=4, language="en")

    result = await generator.generate_iterative({"query": "What is 2+2?", "response": "5", "label_score": 0})

    assert result["evaluation_result"]["scores"] == scores
    assert result["rubric_valid"] is valid
