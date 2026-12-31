"""
Module for computing code correctness scores using test cases.

This module provides functionality to evaluate code solutions against test cases,
checking correctness and providing scoring metrics. It uses the APPS-style
correctness checking approach with timeout handling.
"""

import json
import traceback

from loguru import logger

from .utils import check_correctness as apps_check_correctness


def compute_score(completion, test_cases, continuous=False, timeout=10):
    """
    Compute the correctness score of a code completion against test cases.

    Args:
        completion (str): The code completion to evaluate, potentially including markdown formatting
        test_cases (dict or str): Test cases in dictionary form or JSON string format with 'inputs' and 'outputs' keys
        continuous (bool): If True, compute a partial score based on individual test case results
        timeout (int): Maximum execution time in seconds

    Returns:
        tuple: A tuple containing:
            - bool or float: Success flag (bool) if continuous=False, otherwise ratio of passed tests (float)
            - dict or list: Metadata about the test execution, or list of metadata if continuous=True
    """
    # try to get code solution from completion. if the completion is pure code, this will not take effect.
    solution = completion.split("```python")[-1].split("```")[0]
    success = False
    metadata_list = None
    res = []
    try:
        try:
            if not isinstance(test_cases, dict):
                test_cases = json.loads(test_cases)
        except Exception as e:
            logger.error(f"Error:{e}")

        # Complete check on all in-out pairs first. If there is no failure, per-sample test can be skipped.
        try:
            res, metadata = apps_check_correctness(in_outs=test_cases, generation=solution, timeout=timeout)
            metadata = dict(enumerate(metadata))[0]
            success = all(map(lambda x: x is True, res))
            if success:
                return success, metadata
        except Exception:
            pass

        test_cases_list = []
        inputs = test_cases["inputs"]
        outputs = test_cases["outputs"]
        # pylint: disable=consider-using-enumerate
        for i in range(len(inputs)):
            test_cases_list.append(
                {**test_cases, "inputs": [inputs[i]], "outputs": [outputs[i]]},
            )

        if continuous:
            # per sample test: if continuous score is needed, test 10 samples regardless of failures, from
            # the first one that failed above. The samples before it have passed.
            # do not test all samples cuz some problems have enormous test cases, but go on until one fails:
            # the results above are lost if the code did not end or left the process
            metadata_list = []
            first_failure = next((i for i, x in enumerate(res) if x is not True), 0)
            res_list = [True] * first_failure
            for i, test_case in enumerate(test_cases_list[first_failure:]):
                if i >= 10 and not all(x is True for x in res_list):
                    break
                res, metadata = apps_check_correctness(in_outs=test_case, generation=solution, timeout=timeout)
                try:
                    metadata = dict(enumerate(metadata))[0]  # metadata can be empty occasionally
                except Exception:
                    metadata = {}
                metadata["test_case"] = {}
                metadata["test_case"]["input"] = str(test_case["inputs"][0])
                metadata["test_case"]["output"] = str(test_case["outputs"][0])
                metadata["test_case"]["res"] = str(res)
                metadata_list.append(metadata)
                res_list.extend(res)
            res_count = len(res_list) if len(res_list) > 0 else 1
            success = sum(map(lambda x: x is True, res_list)) / res_count
    except Exception:
        traceback.print_exc(10)
        success = False
        metadata_list = None
    return success, metadata_list
