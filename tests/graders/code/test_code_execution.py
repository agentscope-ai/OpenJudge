#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for CodeExecutionGrader.

Tests code execution evaluation, running small programs against test cases.

Example:
    Run all tests:
    ```bash
    pytest tests/graders/code/test_code_execution.py -v
    ```
"""

import asyncio
import json
import multiprocessing
import os
import threading
import time
from unittest.mock import MagicMock

import pytest

from openjudge.graders.code.code_execution import CodeExecutionGrader
from openjudge.graders.schema import GraderError
from openjudge.runner.grading_runner import GradingRunner


@pytest.mark.unit
class TestCodeExecutionGraderUnit:
    """Unit tests for CodeExecutionGrader - testing isolated functionality"""

    def test_initialization_default_params(self):
        """Test initialization with default parameters"""
        grader = CodeExecutionGrader()
        assert grader.name == "code_execution"
        assert grader.continuous is True
        assert grader.timeout == 10

    @pytest.mark.asyncio
    async def test_framework_not_available(self):
        """Test evaluation when framework is not available"""
        grader = CodeExecutionGrader(test_framework_available=False)
        result = await grader.aevaluate(response="def add(a, b): return a + b")

        assert result.score == 0.0
        assert "not available" in result.reason.lower()

    @pytest.mark.asyncio
    async def test_framework_not_available_default(self):
        """Test that when compute_score module is missing, framework is marked unavailable"""
        # The __init__ will attempt to import compute_score and set
        # test_framework_available=False if the import fails.
        # In this test env, the module is not installed, so it should be False.
        grader = CodeExecutionGrader()
        # If the import fails (likely in test env), framework should be unavailable
        if not grader.test_framework_available:
            result = await grader.aevaluate(response="def add(a, b): return a + b")
            assert result.score == 0.0
            assert "not available" in result.reason.lower()


@pytest.mark.unit
class TestCodeExecutionExtractCode:
    """Tests for the _extract_code method"""

    def test_extract_python_code_block(self):
        """Test extracting code from ```python``` block"""
        grader = CodeExecutionGrader()
        content = "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```"
        code = grader._extract_code(content)

        assert "def add(a, b):" in code
        assert "return a + b" in code

    def test_extract_generic_code_block(self):
        """Test extracting code from ``` (generic) block"""
        grader = CodeExecutionGrader()
        content = "Here is the code:\n```\ndef add(a, b):\n    return a + b\n```"
        code = grader._extract_code(content)

        assert "def add(a, b):" in code

    def test_extract_no_code_block(self):
        """Test extracting when no code block markers exist"""
        grader = CodeExecutionGrader()
        content = "def add(a, b):\n    return a + b"
        code = grader._extract_code(content)

        # Should return the entire content as-is
        assert code == content

    def test_extract_python_block_preferred_over_generic(self):
        """Test that ```python``` block is preferred over generic ``` block"""
        grader = CodeExecutionGrader()
        content = "```python\ndef python_func():\n    pass\n```\n" "```\ndef generic_func():\n    pass\n```"
        code = grader._extract_code(content)

        assert "python_func" in code
        assert "generic_func" not in code

    def test_extract_multiline_code(self):
        """Test extracting multiline code from block"""
        grader = CodeExecutionGrader()
        content = """```python
class Solution:
    def twoSum(self, nums, target):
        seen = {}
        for i, num in enumerate(nums):
            diff = target - num
            if diff in seen:
                return [seen[diff], i]
            seen[num] = i
```"""
        code = grader._extract_code(content)

        assert "class Solution:" in code
        assert "def twoSum" in code

    def test_extract_capitalized_python_tag(self):
        """A ```Python fence extracts the code instead of falling through to
        the whole response (which would fail to execute)"""
        grader = CodeExecutionGrader()
        content = "```Python\ndef add(a, b):\n    return a + b\n```"
        code = grader._extract_code(content)

        assert code == "def add(a, b):\n    return a + b"

    def test_extract_py_alias_tag(self):
        """A ```py fence extracts the code"""
        grader = CodeExecutionGrader()
        content = "```py\nprint(1)\n```"
        code = grader._extract_code(content)

        assert code == "print(1)"

    def test_extract_crlf_python_fence(self):
        """CRLF fences extract the code, not the whole response with markers"""
        grader = CodeExecutionGrader()
        content = "```python\r\nprint(1)\r\n```"
        code = grader._extract_code(content)

        assert code.strip() == "print(1)"
        assert "```" not in code

    def test_extract_python_block_preferred_over_later_generic(self):
        """A tagged python fence wins even when a plain fence comes first"""
        grader = CodeExecutionGrader()
        content = "```\ndef generic_func():\n    pass\n```\n```python\ndef python_func():\n    pass\n```"
        code = grader._extract_code(content)

        assert "python_func" in code
        assert "generic_func" not in code


ADD_CALLS = {"fn_name": "add_up", "inputs": ["1\n2", "3\n4"], "outputs": ["3", "7"]}
ADD_STDIN = {"inputs": ["1 2\n", "3 4\n"], "outputs": ["3\n", "7\n"]}
QUOTED_DATACLASS = """
from dataclasses import dataclass

@dataclass
class Pair:
    a: "int"
    b: "int"

def add_up(a, b):
    pair = Pair(a, b)
    return pair.a + pair.b
"""


@pytest.mark.unit
class TestCodeExecutionWithTestCases:
    """The response is run against the test cases of the sample"""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "test_cases, response, expected",
        [
            (ADD_CALLS, "```python\ndef add_up(a, b):\n    return a + b\n```", 1.0),
            (ADD_CALLS, "def add_up(a, b):\n    return 3", 0.5),
            (ADD_CALLS, "def add_up(a, b):\n    return a - b", 0.0),
            (ADD_CALLS, "def add_up(a, b)\n    return a + b", 0.0),
            (ADD_CALLS, "def plus(a, b):\n    return a + b", 0.0),
            (json.dumps(ADD_CALLS), "class Solution:\n    def add_up(self, a, b):\n        return a + b", 1.0),
            (ADD_STDIN, "a, b = map(int, input().split())\nprint(a + b)", 1.0),
            (ADD_STDIN, "print(3)", 0.5),
            (ADD_CALLS, QUOTED_DATACLASS, 1.0),
            (ADD_CALLS, f"from __future__ import annotations\n{QUOTED_DATACLASS}", 1.0),
            (ADD_STDIN, "from __future__ import annotations\nprint(sum(map(int, input().split())))", 1.0),
            (ADD_STDIN, "import sys\nprint(sum(map(int, sys.stdin.buffer.read().split())))", 1.0),
        ],
    )
    async def test_pass_rate(self, test_cases, response, expected):
        """The score is the ratio of test cases passed"""
        result = await CodeExecutionGrader().aevaluate(response=response, test_cases=test_cases)
        assert result.score == expected
        assert "test cases passed" in result.reason

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "arguments, body, output, expected",
        [
            ("1", "return 3", "[3, 4]", 0.0),
            ("1", "return 3", "[3]", 1.0),  # APPS wraps the expected value
            ("1", "return [(1, 2), (3, 4)]", "[[1, 2], [3, 4]]", 1.0),
            ("1", "return [{}, {'a': 1}]", '[{}, {"a": 1}]', 1.0),
            ("1", "return [{}]", '[{}, {"a": 1}]', 0.0),
            ("1", "return {1: 2}", '{"1": 2}', 1.0),
            ('{"1": 2}\n1', "return args[0][args[1]]", "2", 1.0),
        ],
    )
    async def test_compares_whole_values(self, arguments, body, output, expected):
        """Neither the arguments nor the expected value lose a part"""
        result = await CodeExecutionGrader().aevaluate(
            response=f"def solve(*args):\n    {body}",
            test_cases={"fn_name": "solve", "inputs": [arguments], "outputs": [output]},
        )
        assert result.score == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body, passed",
        [
            ("return a if a < 10 else -1", 10),
            ("while a == 11: pass\n    return a", 11),
            ("return a if a < 11 else exit()", 11),
        ],
    )
    async def test_failure_after_many_passed_tests(self, body, passed):
        """Only some of many test cases are run one by one, but a failure always counts"""
        numbers = [str(i) for i in range(12)]
        result = await CodeExecutionGrader(timeout=1).aevaluate(
            response=f"def same(a):\n    {body}",
            test_cases={"fn_name": "same", "inputs": numbers, "outputs": numbers},
        )
        assert result.score == pytest.approx(passed / 12)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("expression, expected", [("a + b", 1.0), ("3", 0.0)])
    async def test_not_continuous(self, expression, expected):
        """Without partial credit every test case has to pass"""
        result = await CodeExecutionGrader(continuous=False).aevaluate(
            response=f"def add_up(a, b):\n    return {expression}", test_cases=ADD_CALLS
        )
        assert result.score == expected
        assert "error" not in result.metadata

    @pytest.mark.asyncio
    async def test_timeout(self):
        """Code that does not end is stopped after the grader's timeout"""
        start = time.monotonic()
        result = await CodeExecutionGrader(timeout=1).aevaluate(
            response="def add_up(a, b):\n    while True:\n        pass", test_cases=ADD_CALLS
        )
        assert result.score == 0.0
        assert time.monotonic() - start < 14

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "test_cases",
        [
            "not json",
            "[1]",
            {"input": ["1"], "output": ["1"]},
            {"inputs": ["1", "2"], "outputs": ["1"]},
            {"inputs": [], "outputs": []},
            {"inputs": "12", "outputs": "12"},
            {"inputs": [["1", "2"]], "outputs": ["3"]},
            {"fn_name": "add_up", "inputs": ["1\n2"], "outputs": ["three"]},
        ],
    )
    async def test_invalid_test_cases(self, test_cases):
        """Test cases that cannot be run are not the fault of the code"""
        result = await CodeExecutionGrader().aevaluate(response="print(1)", test_cases=test_cases)
        assert isinstance(result, GraderError)

    @pytest.mark.asyncio
    async def test_event_loop_is_not_blocked(self):
        """Other graders go on while the code runs"""
        release = threading.Event()

        def compute_score(**kwargs):
            return release.wait(timeout=30), {}

        grader = CodeExecutionGrader(compute_score=compute_score)
        task = asyncio.create_task(grader.aevaluate(response="print(1)", test_cases=ADD_STDIN))
        await asyncio.sleep(0.1)
        assert not task.done()
        release.set()
        assert (await task).score == 1.0

    @pytest.mark.asyncio
    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
    async def test_works_in_a_forked_process(self):
        """A process that is forked after the first evaluation can evaluate, too"""

        def evaluate():
            result = asyncio.run(grader.aevaluate(response=response, test_cases=ADD_CALLS))
            assert result.score == 1.0

        grader = CodeExecutionGrader()
        response = "def add_up(a, b):\n    return a + b"
        await grader.aevaluate(response=response, test_cases=ADD_CALLS)
        process = multiprocessing.get_context("fork").Process(target=evaluate)
        process.start()
        await asyncio.to_thread(process.join, 60)
        if process.is_alive():
            process.kill()
        assert process.exitcode == 0

    @pytest.mark.asyncio
    async def test_custom_compute_score(self):
        """A compute_score given by the user is the one that is called"""
        compute_score = MagicMock(return_value=(0.6, {}))
        result = await CodeExecutionGrader(compute_score=compute_score).aevaluate(
            response="print(1)", test_cases=ADD_STDIN
        )
        assert result.score == 0.6
        compute_score.assert_called_once_with(completion="print(1)", test_cases=json.dumps(ADD_STDIN), continuous=True)

    @pytest.mark.asyncio
    async def test_runner_passes_test_cases(self):
        """Each sample of a dataset brings its own test cases"""
        response = "def add_up(a, b):\n    return a + b"
        dataset = [
            {"response": response, "test_cases": ADD_CALLS},
            {"response": response, "test_cases": {**ADD_CALLS, "outputs": ["0", "0"]}},
        ]
        runner = GradingRunner({"execution": CodeExecutionGrader()}, show_progress=False)
        results = await runner.arun(dataset)
        assert [result.score for result in results["execution"]] == [1.0, 0.0]


@pytest.mark.unit
class TestCodeExecutionEdgeCases:
    """Edge case tests for CodeExecutionGrader"""

    @pytest.mark.asyncio
    async def test_empty_response(self):
        """Test evaluation with empty response"""
        grader = CodeExecutionGrader(test_framework_available=True)
        result = await grader.aevaluate(response="")

        assert result.score == 0.0

    @pytest.mark.asyncio
    async def test_response_with_only_text(self):
        """Test evaluation with response containing only text, no code"""
        grader = CodeExecutionGrader(test_framework_available=False)
        result = await grader.aevaluate(response="This is just text without any code.")

        assert result.score == 0.0

    def test_custom_timeout(self):
        """Test initialization with custom timeout"""
        grader = CodeExecutionGrader(timeout=30)
        assert grader.timeout == 30

    def test_continuous_flag(self):
        """Test initialization with continuous=False"""
        grader = CodeExecutionGrader(continuous=False)
        assert grader.continuous is False
