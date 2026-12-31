"""Code Execution Evaluation Module.

This module provides functionality for evaluating the correctness of generated code
by executing it against test cases. It includes the CodeExecutionGrader class which
tests code functionality using a testing framework that supports both call-based
and standard input code evaluation methods.

The module is designed to automatically extract code from responses, execute it
against predefined test cases, and provide scores based on the pass rate of those tests.
"""

import asyncio
import json
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

from loguru import logger

from openjudge.evaluation_strategy import BaseEvaluationStrategy
from openjudge.graders.base_grader import BaseGrader
from openjudge.graders.schema import GraderError, GraderMode, GraderScore
from openjudge.utils.markdown import extract_first_python_code

_EXECUTOR: ThreadPoolExecutor | None = None


def _create_executor() -> None:
    """Create the thread that runs one sample at a time.

    Programs that compete for the CPU would run into the timeout.
    """
    global _EXECUTOR
    _EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="code-execution")


_create_executor()
if hasattr(os, "register_at_fork"):
    # A forked process inherits the executor, but not its thread
    os.register_at_fork(after_in_child=_create_executor)


class CodeExecutionGrader(BaseGrader):
    """
    Executes code against test cases and evaluates correctness based on test case results.

    This reward model evaluates code by executing it against test cases using a testing framework
    that supports both call-based and standard input code evaluation methods.
    """

    def __init__(
        self,
        continuous: bool = True,
        timeout: int = 10,
        test_framework_available: bool = True,
        compute_score: Any = None,
        strategy: BaseEvaluationStrategy | None = None,
        **kwargs: Any,
    ):
        """
        CodeExecutionGrader constructor.
        Args:
            continuous (bool): Whether to continue executing code after a failure.
            timeout (int): Timeout for code execution in seconds.
            test_framework_available (bool): Whether the testing framework is available.
            compute_score (Any): Function to compute the score, called with ``completion``,
                ``test_cases`` (JSON) and ``continuous``, for one sample at a time. Defaults to
                running the test cases.
            strategy (BaseEvaluationStrategy): Evaluation strategy.
        """
        super().__init__(
            name="code_execution",
            mode=GraderMode.POINTWISE,
            description="Executes code against test cases and evaluates correctness based on test case results",
            strategy=strategy,
            **kwargs,
        )

        self.continuous = continuous
        self.timeout = timeout
        self.test_framework_available = test_framework_available
        self.compute_score = compute_score

        if test_framework_available and compute_score is None:
            try:
                from openjudge.graders.code._utils import compute_score

                self.compute_score = partial(compute_score, timeout=timeout)
            except ImportError as e:
                logger.warning(f"Warning: Code testing framework not available: {e}")
                self.test_framework_available = False

    def _extract_code(self, content: str) -> str:
        """
        Extract code from content

        Args:
            content: Text content that may contain code blocks

        Returns:
            Extracted code
        """
        # Shared fence parser: case-insensitive python/py/python3 tags and
        # CRLF-safe, unlike the previous hand-rolled "```python\n" pattern
        # that fell through to the whole content (markers included) for
        # ```Python, ```py or CRLF responses.
        code = extract_first_python_code(content)
        return content if code is None else code

    @staticmethod
    def _parse_test_cases(test_cases: dict[str, Any] | str) -> dict[str, Any]:
        """
        Parse the test cases and check that they can be run

        Args:
            test_cases: Test cases in APPS format or their JSON string

        Returns:
            Test cases as a dictionary

        Raises:
            KeyError, TypeError, ValueError: If the test cases are not in the format
        """
        if isinstance(test_cases, str):
            test_cases = json.loads(test_cases)
        inputs, outputs = test_cases["inputs"], test_cases["outputs"]
        if not inputs or len(inputs) != len(outputs):
            raise ValueError("inputs and outputs must have the same length, at least 1")
        if isinstance(inputs, str) or not all(isinstance(text, str) for text in [*inputs, *outputs]):
            raise TypeError("inputs and outputs must be lists of strings")
        if test_cases.get("fn_name") is not None:
            for value in [*"\n".join(inputs).split("\n"), *outputs]:
                json.loads(value)
        return test_cases

    async def _aevaluate(
        self,
        response: str,
        test_cases: dict[str, Any] | str | None = None,
    ) -> GraderScore | GraderError:
        """Evaluate code by executing it against test cases.

        Tests the functional correctness of generated code by executing it
        with predefined test cases. This grader checks if the code produces
        the expected outputs for given inputs, verifying its correctness.

        Args:
            response (str): The code to evaluate, potentially containing
                         markdown-style code blocks.
            test_cases (dict | str | None): The test cases in APPS format, as a dictionary or
                         its JSON string. ``inputs`` and ``outputs`` are lists of strings of the
                         same length. With ``fn_name``, that function is called: each input holds
                         one JSON value per line for each argument, and each output is a JSON
                         value. Otherwise the code reads the input from stdin and prints the output.

        Returns:
            GraderScore: The code execution evaluation result. A GraderError if test_cases
                is not in the format above.
                - score (float): Execution score (0.0-1.0) based on test case results
                - reason (str): Explanation of the execution results
                - metadata (Dict[str, Any]): Additional information including:
                    * extracted_code: The code extracted from the response
                    * execution_results: Detailed results of code execution
                    * passed_tests: Number of passed test cases
                    * total_tests: Total number of test cases

        Example:
            >>> grader = CodeExecutionGrader()
            >>> test_cases = {"fn_name": "add", "inputs": ["1\\n2", "3\\n4"], "outputs": ["3", "7"]}
            >>> code_response = "def add(a, b):\\n    return a + b"
            >>> result = await grader.aevaluate(response=code_response, test_cases=test_cases)
            >>> print(result.score, result.reason)
            1.0 All test cases passed successfully

            >>> # Example with failing code
            >>> bad_code = "def add(a, b):\\n    return a - b"
            >>> result = await grader.aevaluate(response=bad_code, test_cases=test_cases)
            >>> print(result.score, result.reason)
            0.0 No test cases passed
        """
        # Extract code from response
        content = response
        extracted_code = self._extract_code(content)

        # Default values
        score = 0.0
        reason = "No evaluation performed"
        extra_data = {"extracted_code": extracted_code}

        # Check if testing framework is available
        if not self.test_framework_available:
            reason = "Code testing framework not available"
            extra_data["error"] = reason
        else:
            if not test_cases:
                reason = "No test cases available for evaluation"
            elif not extracted_code:
                score = 0.0
                reason = "No valid code extracted from response"
                extra_data["test_cases"] = test_cases
            else:
                # Wrongly formatted test cases say nothing about the code
                try:
                    test_cases = self._parse_test_cases(test_cases)
                except (KeyError, TypeError, ValueError) as e:
                    return GraderError(
                        name=self.name,
                        reason="test_cases are not in the format that CodeExecutionGrader expects",
                        error=f"Invalid test cases: {e!r}",
                    )
                test_cases_str = json.dumps(test_cases)

                # Evaluate code using testing framework
                try:
                    # In a thread, because it waits for the code to finish
                    run = partial(
                        self.compute_score,
                        completion=extracted_code,
                        test_cases=test_cases_str,
                        continuous=self.continuous,
                    )
                    success, _ = await asyncio.get_running_loop().run_in_executor(_EXECUTOR, run)

                    # Determine score based on success rate
                    if isinstance(success, bool):
                        pass_rate = 1.0 if success else 0.0
                    else:
                        pass_rate = float(success)

                    # Score is always between 0 and 1
                    score = pass_rate

                    # Generate reason based on results
                    if pass_rate == 1.0:
                        reason = "All test cases passed successfully"
                    elif pass_rate == 0.0:
                        reason = "No test cases passed"
                    else:
                        reason = f"Partial success: {pass_rate * 100:.1f}% of test cases passed"

                    # Include metadata in extra_data
                    extra_data = {
                        "extracted_code": extracted_code,
                        "test_cases": test_cases,
                        "pass_rate": pass_rate,
                    }

                except Exception as e:
                    error_traceback = traceback.format_exc()
                    score = 0.0
                    reason = f"Evaluation error: {str(e)}"
                    extra_data = {
                        "extracted_code": extracted_code,
                        "test_cases": test_cases,
                        "error": str(e),
                        "traceback": error_traceback,
                    }

        # Single return statement at the end of the function
        return GraderScore(
            name=self.name,
            score=score,
            reason=reason,
            metadata=extra_data,
        )
