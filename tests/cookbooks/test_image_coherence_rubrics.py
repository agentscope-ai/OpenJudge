# -*- coding: utf-8 -*-
"""Regression tests for the image coherence rubrics cookbook.

These tests intentionally avoid importing the cookbook module (matching the
skills_evaluation precedent) so dependency and structure regressions can be
detected in a bare checkout.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COOKBOOK_PATH = REPO_ROOT / "cookbooks" / "image_coherence_rubrics" / "image_coherence_rubrics.py"


def _cookbook_tree() -> ast.AST:
    return ast.parse(COOKBOOK_PATH.read_text(encoding="utf-8"))


def test_cookbook_generates_rubrics_once_and_reuses_them() -> None:
    """The generate-once-reuse pattern: one generator call outside the loop,
    one ImageCoherenceGrader built with the generated rubrics."""
    source = COOKBOOK_PATH.read_text(encoding="utf-8")
    tree = _cookbook_tree()

    assert "TaskBasedRubricGenerator(" in source
    assert "await generator.generate(" in source
    assert "ImageCoherenceGrader(model=model, rubrics=rubrics)" in source

    # The rubric generation must happen once, before the per-sample loop.
    generate_line = min(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Await) and "generator.generate" in ast.unparse(node)
    )
    loop_line = min(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.For) and ast.unparse(node).startswith("for sample in SAMPLES:")
    )
    assert generate_line < loop_line


def test_cookbook_compares_against_built_in_rubric_with_human_labels() -> None:
    """The comparison arm: same candidates through the default rubric, and
    agreement with human labels via the repo's CorrelationAnalyzer."""
    source = COOKBOOK_PATH.read_text(encoding="utf-8")

    assert "ImageCoherenceGrader(model=model)  # built-in rubric" in source
    assert "CorrelationAnalyzer()" in source
    assert '"human_score"' in source


def test_cookbook_shows_grader_errors_in_the_table() -> None:
    """Failed evaluations appear in the table and never reach the analyzer,
    instead of crashing the example on a GraderError's missing ``.score``."""
    source = COOKBOOK_PATH.read_text(encoding="utf-8")

    assert "from openjudge.graders.schema import GraderError, GraderResult, GraderScore" in source
    assert "isinstance(result, GraderError)" in source
    assert "scored by both rubrics" in source
    assert "_shared_labeled_results(" in source


def _load_shared_labeled_results():
    """Compile ``_shared_labeled_results`` from the cookbook source.

    Extracting the function via its AST keeps this file independent of the
    cookbook module's model dependencies while still exercising the real
    implementation.
    """
    schema = pytest.importorskip("openjudge.graders.schema")
    tree = ast.parse(COOKBOOK_PATH.read_text(encoding="utf-8"))
    fn = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_shared_labeled_results"
    )
    namespace = {
        "Any": Any,
        "Dict": Dict,
        "List": List,
        "Tuple": Tuple,
        "GraderResult": schema.GraderResult,
        "GraderScore": schema.GraderScore,
    }
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(COOKBOOK_PATH), "exec"), namespace)
    return schema, namespace["_shared_labeled_results"]


def test_shared_subset_drops_samples_where_either_grader_fails() -> None:
    """A sample where only ONE grader fails drops out of the shared subset,
    so both correlations are always computed on the same samples."""
    schema, shared = _load_shared_labeled_results()

    def score(value: float) -> "schema.GraderScore":
        return schema.GraderScore(name="stub", score=value, reason="stub")

    def error() -> "schema.GraderError":
        return schema.GraderError(name="stub", error="simulated timeout", reason="stub")

    samples = [{"human_score": 5}, {"human_score": 2}, {"human_score": 4}, {"human_score": 2}]

    # built-in fails on sample 2, generated fails on sample 4
    rows = shared(samples, [score(5), error(), score(4), score(2)], [score(5), score(2), score(4), error()])
    assert [row[0] for row in rows] == [5, 4]

    # swapping which grader fails on each sample keeps the subset identical
    rows_swapped = shared(samples, [score(5), score(2), score(4), error()], [score(5), error(), score(4), score(2)])
    assert [row[0] for row in rows_swapped] == [5, 4]

    # every returned row is a valid (label, score, score) triple — no GraderError leaks
    assert all(isinstance(row[1], schema.GraderScore) and isinstance(row[2], schema.GraderScore) for row in rows)

    # unlabeled samples never enter the subset even when both rubrics score them
    mixed = samples + [{"no_label": True}]
    assert [
        row[0]
        for row in shared(
            mixed, [score(5), error(), score(4), score(2), score(1)], [score(5), score(2), score(4), error(), score(1)]
        )
    ] == [5, 4]
