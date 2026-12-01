# -*- coding: utf-8 -*-
"""Regression tests for the rubric generation cookbook.

These tests intentionally avoid importing the cookbook module so dependency
declaration regressions can be detected in a bare checkout, following the
convention of ``test_skills_evaluation.py``.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COOKBOOK_PATH = REPO_ROOT / "cookbooks" / "rubric_generation" / "rubric_generation.py"


def _module_tree() -> ast.Module:
    return ast.parse(COOKBOOK_PATH.read_text(encoding="utf-8"))


def _function_def(tree: ast.Module, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"function {name} not found in cookbook")


def _call_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            func = child.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                names.add(f"{func.value.id}.{func.attr}")
    return names


def _kwargs_of_llm_grader_call(node: ast.AST) -> dict[str, ast.AST]:
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name) and child.func.id == "LLMGrader":
            return {kw.arg: kw.value for kw in child.keywords if kw.arg}
    raise AssertionError("LLMGrader(...) call not found")


def test_task_pipeline_generates_one_rubric_outside_grading() -> None:
    """evaluate_task must generate the rubric once, then grade all candidates."""
    task_fn = _function_def(_module_tree(), "evaluate_task")

    assert "generate_shared_rubric" in _call_names(task_fn)
    # The grading loop cannot regenerate rubrics: candidates flow only into
    # evaluate_candidates, which never calls the rubric generator.
    candidates_fn = _function_def(_module_tree(), "evaluate_candidates")

    assert "TaskBasedRubricGenerator" not in _call_names(candidates_fn)
    assert "generate_shared_rubric" not in _call_names(candidates_fn)


def test_rubric_grader_renders_rubrics_through_template() -> None:
    """build_rubric_grader must pass rubrics and the pointwise template."""
    builder = _function_def(_module_tree(), "build_rubric_grader")
    kwargs = _kwargs_of_llm_grader_call(builder)
    argument_names = set(kwargs)

    assert "rubrics" in argument_names
    assert "template" in argument_names
    assert "task_description_section" in argument_names

    # Criteria are rendered as one bullet block shared by every candidate.
    rubrics_expr = ast.unparse(kwargs["rubrics"])
    assert "'- {}'.format(item) for item in rubrics" in rubrics_expr


def test_generator_is_used_standalone_before_any_grader() -> None:
    """Step 1 wires TaskBasedRubricGenerator directly, not via a packaged generator."""
    step_one = _function_def(_module_tree(), "generate_shared_rubric")
    call_names = _call_names(step_one)

    assert "TaskBasedRubricGenerator" in call_names
    assert "SimpleRubricsGenerator" not in call_names


def test_default_example_compares_multiple_candidates() -> None:
    tree = _module_tree()
    assignments = {
        node.targets[0].id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    outputs = ast.literal_eval(assignments["DEFAULT_MODEL_OUTPUTS"])

    assert len(outputs) >= 2
    assert len(set(outputs.values())) == len(outputs), "candidates must be distinct responses"


def test_cookbook_runtime_dependencies_are_declared() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = {
        dep.split("[", 1)[0].split(">=", 1)[0].split("<", 1)[0].lower() for dep in pyproject["project"]["dependencies"]
    }

    assert "fire" in dependencies
    assert "loguru" in dependencies
