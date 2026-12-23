# -*- coding: utf-8 -*-
"""
Score Utilities

Functions for reading the score out of a parsed judge reply.
"""

from typing import Any, Dict


class MissingScoreError(ValueError):
    """The judge replied, but the reply has no score.

    Attributes:
        reason (str): The explanation the judge gave, if any.
    """

    def __init__(self, reason: str = ""):
        """
        Initialize MissingScoreError.

        Args:
            reason: The explanation the judge gave, if any.
        """
        super().__init__("Judge response is missing a score")
        self.reason = reason


def require_score(parsed: Dict[str, Any], min_values: int = 1) -> Any:
    """
    Return the score of a parsed judge reply, or raise if it has none

    Args:
        parsed: Parsed judge reply
        min_values: Fewest values a score given as a list must hold (default: 1)

    Returns:
        The score exactly as the judge gave it: a number or a list of numbers

    Raises:
        MissingScoreError: If the score is absent or null, or is a list that is
            too short or contains null

    Example:
        >>> require_score({"score": 0, "reason": "Unrelated image"})
        0
    """
    score = parsed.get("score")
    if score is None or (isinstance(score, list) and (len(score) < min_values or None in score)):
        raise MissingScoreError(reason=str(parsed.get("reason") or ""))
    return score
