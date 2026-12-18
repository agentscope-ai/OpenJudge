"""Number Accuracy Grader Module.

This module implements a grader that evaluates the numerical accuracy of response content
by comparing numbers extracted from the response text with those in a reference response text.
It is particularly useful for evaluating mathematical computations, data reporting,
and other content where numeric precision is important.

The NumberAccuracyGrader class identifies numerical values in both texts and compares
them with a configurable tolerance to determine accuracy scores.
"""

import re
from decimal import MAX_EMAX, MIN_EMIN, ROUND_CEILING, Context, Decimal
from typing import Any, List

from openjudge.evaluation_strategy import BaseEvaluationStrategy
from openjudge.graders.base_grader import BaseGrader
from openjudge.graders.schema import GraderMode, GraderScore


class NumberAccuracyGrader(BaseGrader):
    """
    Check numerical calculation accuracy by comparing numbers in response vs reference response content.

    This reward verifies if the numbers in the response content match
    the numbers in the reference_response content within a specified tolerance.

    Methods:
        evaluate: Extracts and compares numbers between response and reference_response content.

    Examples:
        >>> grader = NumberAccuracyGrader(tolerance=1e-6)
        >>> result = await grader.aevaluate(
        ...     response="The result is 3.14159",
        ...     reference_response="The result is 3.14159"
        ... )
        >>> print(result.score)
        1.0
        >>> result = await grader.aevaluate(
        ...     response="The result is 3.14",
        ...     reference_response="The result is 3.14159"
        ... )
        >>> print(result.score)
        0.0
    """

    def __init__(
        self,
        tolerance: float = 1e-6,
        strategy: BaseEvaluationStrategy | None = None,
        *,
        parse_ranges: bool = False,
        parse_grouped_numbers: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Initialize NumberAccuracyGrader.

        Args:
            tolerance: Tolerance for number comparison. Default is 1e-6.
            strategy: The evaluation strategy to use. Defaults to DirectEvaluationStrategy.
            parse_ranges: Treat a hyphen immediately after a digit as a separator.
                Defaults to False, preserving minus signs in expressions such as 5-3.
            parse_grouped_numbers: Treat comma-separated thousands as one number.
                Defaults to False, so compact lists such as [1,200] contain two numbers.
            **kwargs: Additional keyword arguments passed to BaseGrader.

        Example:
            >>> grader = NumberAccuracyGrader(tolerance=0.01)
        """
        super().__init__(
            name="number_accuracy",
            mode=GraderMode.POINTWISE,
            description="Check numerical calculation accuracy by comparing numbers in response "
            "vs reference_response content",
            strategy=strategy,
            **kwargs,
        )
        self.tolerance = tolerance
        self.parse_ranges = parse_ranges
        # Only the opt-in range mode treats digit-adjacent hyphens as separators.
        optional_minus = r"(?:(?<!\d)[-\u2212])?" if parse_ranges else r"[-\u2212]?"
        integer = r"(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)" if parse_grouped_numbers else r"\d+"
        self._number_pattern = re.compile(optional_minus + rf"(?:{integer}\.?\d*|\.\d+)(?:[eE][-+\u2212]?\d+)?")

    @staticmethod
    def _normalize_number(token: str) -> str:
        """Normalize a matched numeric token for float and Decimal parsing.

        Remove digit grouping and replace Unicode minus signs with ASCII hyphens.

        Args:
            token: A numeric token as matched by the number pattern.

        Returns:
            An equivalent numeric token accepted by float and Decimal.
        """
        return token.replace(",", "").replace("\u2212", "-")

    def _extract_numbers(self, text: str) -> List[float]:
        """
        Extract numbers from text.

        With parse_ranges enabled, a hyphen immediately after a digit is read
        as a separator rather than as the minus sign of the second number.

        Args:
            text: Input text to extract numbers from.

        Returns:
            List[float]: List of extracted numbers as floats.

        Example:
            >>> grader = NumberAccuracyGrader()
            >>> grader._extract_numbers("The result is 3.14 and 42")
            [3.14, 42.0]
        """
        numbers = self._number_pattern.findall(text)
        return [float(self._normalize_number(n)) for n in numbers if n]

    def _within_tolerance(self, response: str, reference: str) -> bool:
        """Compare original numeric tokens without rounding them to floats.

        Args:
            response: Numeric token from the generated response.
            reference: Numeric token from the reference response.

        Returns:
            Whether the absolute difference is at most the configured tolerance.
        """
        tolerance = Decimal(str(self.tolerance))
        response = self._normalize_number(response)
        reference = self._normalize_number(reference)
        if not tolerance.is_finite():
            return abs(float(response) - float(reference)) <= self.tolerance

        left, right = Decimal(response), Decimal(reference)
        # Round the nonnegative difference upwards with enough precision to
        # represent the tolerance exactly. It cannot round across the threshold,
        # even when tiny differences would disappear in the default context.
        context = Context(
            prec=max(28, len(tolerance.as_tuple().digits)),
            rounding=ROUND_CEILING,
            Emin=MIN_EMIN,
            Emax=MAX_EMAX,
            traps=[],
        )
        difference = context.subtract(max(left, right), min(left, right))
        return difference <= tolerance

    async def _aevaluate(self, response: str, reference_response: str) -> GraderScore:
        """
        Calculate number accuracy by comparing extracted numbers from both texts.

        This method extracts numerical values from both the response and reference_response texts,
        then compares them in order to compute an accuracy score. The score represents the
        proportion of numbers in the reference_response that were correctly reproduced in the response text.
        Numbers are compared with a tolerance threshold to account for floating-point precision issues.

        Args:
            response (str): Generated content to evaluate. This is typically the output
                from a language model that we want to assess for numerical accuracy.
            reference_response (str): Reference answer containing expected numbers. The numbers
                in this text are considered the reference response.

        Returns:
            GraderScore: Result containing the number accuracy score and explanation.
                - score (float): Proportion of correctly matched numbers (between 0.0 and 1.0)
                - reason (str): Explanation of the scoring result including count of correct numbers
                - metadata (Dict): Contains details about extracted numbers and comparison including:
                    - accuracy (float): Computed accuracy score
                    - correct_numbers (int): Count of correctly matched numbers
                    - total_reference_response_numbers (int): Total count of numbers in reference_response text
                    - response_numbers (List[float]): Numbers extracted from response text
                    - reference_response_numbers (List[float]): Numbers extracted from reference_response text
                    - tolerance (float): Tolerance used for number comparison

        Examples:
            >>> grader = NumberAccuracyGrader(tolerance=1e-6)
            >>> result = await grader.aevaluate(
            ...     response="The result is 3.14159",
            ...     reference_response="The result is 3.14159"
            ... )
            >>> print(result.score)
            1.0
            >>> print(result.reason)
            Number accuracy: 1/1 numbers correct
            >>> result = await grader.aevaluate(
            ...     response="The temperatures are 25.5 and 30.2 degrees",
            ...     reference_response="The temperatures are 25.5 and 30.0 degrees"
            ... )
            >>> print(result.score)
            0.5
            >>> print(result.reason)
            Number accuracy: 1/2 numbers correct
        """
        response_numbers = self._extract_numbers(response)
        reference_response_numbers = self._extract_numbers(reference_response)

        if not reference_response_numbers:
            return GraderScore(
                name=self.name,
                score=0.0,
                reason="No reference_response numbers to compare",
                metadata={
                    "response_numbers": response_numbers,
                    "reference_response_numbers": reference_response_numbers,
                },
            )
        if not response_numbers:
            return GraderScore(
                name=self.name,
                score=0.0,
                reason="No numbers found in response content",
                metadata={
                    "response_numbers": response_numbers,
                    "reference_response_numbers": reference_response_numbers,
                },
            )

        # Compare numbers (match in order)
        response_tokens = self._number_pattern.findall(response)
        reference_tokens = self._number_pattern.findall(reference_response)
        correct = 0
        total = min(len(response_numbers), len(reference_response_numbers))

        for i in range(total):
            if self._within_tolerance(response_tokens[i], reference_tokens[i]):
                correct += 1

        accuracy = correct / len(reference_response_numbers) if reference_response_numbers else 0.0

        return GraderScore(
            name=self.name,
            score=accuracy,
            reason=f"Number accuracy: {correct}/{len(reference_response_numbers)} numbers correct",
            metadata={
                "accuracy": accuracy,
                "correct_numbers": correct,
                "total_reference_response_numbers": len(reference_response_numbers),
                "response_numbers": response_numbers,
                "reference_response_numbers": reference_response_numbers,
                "tolerance": self.tolerance,
            },
        )
