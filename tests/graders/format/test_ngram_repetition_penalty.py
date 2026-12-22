# -*- coding: utf-8 -*-
"""Public scoring regressions for repetition penalty thresholds."""

import pytest

from openjudge.graders.format.ngram_repetition_penalty import (
    NgramRepetitionPenaltyGrader,
)
from openjudge.utils.tokenizer import TokenizerEnum


@pytest.mark.unit
@pytest.mark.parametrize(
    "n,response,min_scaling,expected_rate,expected_score",
    [
        (1, "alpha beta gamma alpha", 0.5, 0.25, 0.0),
        (1, "alpha beta alpha beta", 0.5, 0.5, 0.0),
        (2, "alpha alpha alpha alpha beta", 0.5, 0.5, 0.0),
        (3, "alpha alpha alpha alpha alpha beta", 0.5, 0.5, 0.0),
        (1, "alpha beta alpha beta alpha beta alpha beta", 0.75, 0.75, 0.0),
        (1, "alpha beta alpha beta alpha", 0.5, 0.6, -0.4),
        (1, "alpha beta alpha beta alpha beta alpha beta", 0.5, 0.75, -1.0),
        (1, "alpha beta gamma delta", 0.0, 0.0, 0.0),
        (1, "alpha beta alpha beta", 0.0, 0.5, -1.0),
    ],
)
async def test_soft_penalty_starts_above_min_scaling(
    n: int, response: str, min_scaling: float, expected_rate: float, expected_score: float
) -> None:
    """Score actual tokenized responses without penalizing the threshold itself."""
    grader = NgramRepetitionPenaltyGrader(
        n=n,
        use_soft_penalty=True,
        min_scaling=min_scaling,
        max_penalty=-2.0,
        tokenizer_type=TokenizerEnum.simple,
    )

    result = await grader.aevaluate(response=response)

    assert result.score == pytest.approx(expected_score)
    assert result.metadata["penalty"] == pytest.approx(expected_score)
    assert result.metadata["repetition_rate"] == pytest.approx(expected_rate)
    assert result.metadata["penalty_mode"] == "soft"


@pytest.mark.unit
@pytest.mark.parametrize(
    "response,expected_score",
    [("alpha beta alpha beta", 0.0), ("alpha beta alpha beta alpha beta alpha beta", -0.25)],
)
async def test_hard_penalty_threshold_is_unchanged(response: str, expected_score: float) -> None:
    """Hard penalties still apply only above their configured threshold."""
    grader = NgramRepetitionPenaltyGrader(n=1, penalty_threshold=0.5, tokenizer_type=TokenizerEnum.simple)

    result = await grader.aevaluate(response=response)

    assert result.score == pytest.approx(expected_score)
    assert result.metadata["penalty_mode"] == "hard"


@pytest.mark.unit
@pytest.mark.parametrize(
    "response",
    [
        "🦊🐻🐼🐨🐯🦁🐮🐷🐸🐵",
        "蒹葭苍苍，白露为霜。所谓伊人，在水一方。溯洄从之，道阻且长。",
    ],
)
async def test_non_repetitive_text_scores_zero(response: str) -> None:
    """Distinct partial-character tokens do not collapse into repeated tokens."""
    grader = NgramRepetitionPenaltyGrader()

    result = await grader.aevaluate(response=response)

    assert result.metadata["repetition_rate"] == pytest.approx(0.0)
    assert result.score == pytest.approx(0.0)


@pytest.mark.unit
async def test_repeated_non_ascii_text_is_still_penalised() -> None:
    """Repeated non-ASCII text is still penalised."""
    grader = NgramRepetitionPenaltyGrader()

    result = await grader.aevaluate(response="🦊🐻🐼" * 10)

    assert result.score < 0


@pytest.mark.unit
async def test_special_token_text_is_graded() -> None:
    """Special-token strings are treated as ordinary text instead of raising."""
    grader = NgramRepetitionPenaltyGrader()

    result = await grader.aevaluate(response="The end marker is <|endoftext|>.")

    assert result.score == pytest.approx(0.0)
