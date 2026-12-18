# -*- coding: utf-8 -*-
"""Digit grouping must not change a numerical evaluation."""

import pytest

from openjudge.graders.text.number_accuracy import NumberAccuracyGrader


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response,reference,score",
    [
        ("Revenue was 1,234,567.50", "Revenue was 1234567.5", 1.0),
        ("Growth was -2,450", "Growth was -2450", 1.0),
        ("The value is −1,234e−2", "The value is -12.34", 1.0),
        ("Results: 12, 30, 400", "Results: 12 30 400", 1.0),
        ("The result is 1,200", "The result is 1,500", 0.0),
    ],
)
async def test_grouped_numbers_are_compared_as_one_value(response, reference, score):
    """Preserve both numbers separated by punctuation and grouped decimal values."""
    result = await NumberAccuracyGrader(parse_grouped_numbers=True).aevaluate(
        response=response, reference_response=reference
    )
    assert result.score == pytest.approx(score)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("reference,score", [("[1, 200]", 1.0), ("[1200]", 0.0)])
async def test_default_preserves_compact_numeric_lists(reference, score):
    """A comma still separates numbers unless grouping is enabled."""
    result = await NumberAccuracyGrader().aevaluate(response="[1,200]", reference_response=reference)
    assert result.score == pytest.approx(score)
    assert result.metadata["response_numbers"] == [1.0, 200.0]
