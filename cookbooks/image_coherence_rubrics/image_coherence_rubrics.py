#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image-Text Coherence with Generated Rubrics

Demonstrates the generate-once-reuse-everywhere pattern for rubrics:

    Step 1: Generate evaluation rubrics ONCE from a shared task description
            with TaskBasedRubricGenerator.
    Step 2: Pass the generated criteria into ImageCoherenceGrader(rubrics=...)
            and judge every candidate against the SAME criteria.
    Step 3: Compare the generated rubrics against the grader's built-in
            rubric on the same samples. When human labels are available,
            report each variant's coverage and its Pearson correlation with
            the human scores (via CorrelationAnalyzer), both computed on the
            shared subset of labeled samples that both variants scored.

Why generate once and reuse? Rubric generation costs one extra LLM call per
task, not per candidate. Reusing one rubric also keeps every candidate on
identical criteria, which is what makes scores comparable across candidates.

Usage:
    export OPENAI_API_KEY=your_api_key
    export OPENAI_BASE_URL=https://your-api-endpoint  # optional

    python image_coherence_rubrics.py

The example image URLs are placeholders — swap in your own images and human
labels to reproduce the agreement comparison on your data.
"""

import asyncio
import os
from typing import Any, Dict, List, Tuple

from openjudge.analyzer.validation import CorrelationAnalyzer
from openjudge.generator.simple_rubric import TaskBasedRubricGenerator
from openjudge.graders.multimodal import ImageCoherenceGrader, MLLMImage
from openjudge.graders.schema import GraderError, GraderResult, GraderScore
from openjudge.models.openai_chat_model import OpenAIChatModel

# =============================================================================
# Shared task description — the single source the rubric is generated from
# =============================================================================

TASK_DESCRIPTION = (
    "Evaluate how coherently an illustration image fits into a document. "
    "The image content must match the topic of the surrounding paragraphs, "
    "and its placement should support the narrative instead of interrupting it."
)
SCENARIO = "Automated document illustration review for a content team"

# =============================================================================
# Example samples — one shared candidate set judged by both rubric variants.
# `human_score` is an optional 1-5 label from a human reviewer; it powers the
# agreement comparison in step 3. Replace images and labels with your own.
# =============================================================================

SAMPLES: List[Dict[str, Any]] = [
    {
        "context_above": "Quarterly revenue grew 25% year over year, driven by subscriptions.",
        "image_url": "https://example.com/images/revenue_chart.png",
        "context_below": "Figure 1 breaks the growth down by region.",
        "human_score": 5,
    },
    {
        "context_above": "Our onboarding flow takes under three minutes to complete.",
        "image_url": "https://example.com/images/legacy_architecture.png",
        "context_below": "Figure 2 shows the current signup screens.",
        "human_score": 2,
    },
    {
        "context_above": "The manufacturing process relies on three precision stages.",
        "image_url": "https://example.com/images/assembly_line.png",
        "context_below": "Each stage is described in the sections that follow.",
        "human_score": 4,
    },
    {
        "context_above": "Customer support response times improved sharply in May.",
        "image_url": "https://example.com/images/office_photo.png",
        "context_below": "The remaining sections cover hiring plans.",
        "human_score": 2,
    },
]


def _response_for(sample: Dict[str, Any]) -> list:
    """Mixed list the multimodal graders expect: text, image, text."""
    return [sample["context_above"], MLLMImage(url=sample["image_url"]), sample["context_below"]]


async def _generate_rubrics(model: OpenAIChatModel) -> List[str]:
    """Generate the shared rubric once from the task description.

    ``sample_queries`` goes to ``generate()`` — it gives the LLM a feel for
    the queries that will be evaluated, not to the constructor.
    """
    generator = TaskBasedRubricGenerator(
        model=model,
        task_description=TASK_DESCRIPTION,
        scenario=SCENARIO,
    )
    return await generator.generate(sample_queries=[s["context_above"] for s in SAMPLES])


def _pearson_note() -> str:
    """One-line pointer to the analyzer used for the agreement comparison."""
    return "Agreement = Pearson correlation between grader scores and human labels (CorrelationAnalyzer)."


def _fmt_cell(result: GraderResult) -> str:
    """Table cell for one evaluation: the score, or why it failed.

    A failed evaluation comes back as ``GraderError`` and has no ``.score``;
    surfacing its message keeps the example running instead of crashing.
    """
    if isinstance(result, GraderError):
        return f"error: {result.error[:24]}"
    return f"{result.score:.2f}"


def _shared_labeled_results(
    samples: List[Dict[str, Any]],
    default_results: List[GraderResult],
    custom_results: List[GraderResult],
) -> List[Tuple[Any, GraderScore, GraderScore]]:
    """Labeled samples where BOTH rubrics returned a valid score.

    Both correlations are computed on this same subset, so a difference
    between them cannot come from the two variants being evaluated on
    different samples.
    """
    return [
        (sample["human_score"], default_result, custom_result)
        for sample, default_result, custom_result in zip(samples, default_results, custom_results)
        if "human_score" in sample
        and isinstance(default_result, GraderScore)
        and isinstance(custom_result, GraderScore)
    ]


async def main() -> None:
    """Generate rubrics once, judge every candidate against them, compare
    the generated rubric with the built-in one against human labels."""
    model = OpenAIChatModel(model="gpt-4o-mini", stream=False)

    # ------------------------------------------------------------------
    # Step 1: generate the rubric ONCE from the shared task description.
    # One LLM call total — not one per candidate.
    # ------------------------------------------------------------------
    rubrics = await _generate_rubrics(model)

    print("=" * 72)
    print("Generated rubrics (single source of truth for every candidate):")
    for i, rubric in enumerate(rubrics, 1):
        print(f"  {i}. {rubric}")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Step 2: judge every candidate against the SAME generated criteria,
    # and against the grader's built-in rubric for comparison.
    # ------------------------------------------------------------------
    default_grader = ImageCoherenceGrader(model=model)  # built-in rubric
    custom_grader = ImageCoherenceGrader(model=model, rubrics=rubrics)  # generated

    default_results: List[GraderResult] = []
    custom_results: List[GraderResult] = []
    for sample in SAMPLES:
        response = _response_for(sample)
        default_results.append(await default_grader.aevaluate(response=response))
        custom_results.append(await custom_grader.aevaluate(response=response))

    # ------------------------------------------------------------------
    # Step 3: side-by-side scores, then agreement with the human labels.
    # ------------------------------------------------------------------
    print(f"\n{'sample':<8}{'human':<8}{'built-in':<10}{'generated':<11}")
    for i, sample in enumerate(SAMPLES):
        human = sample.get("human_score", "-")
        print(f"{i + 1:<8}{human:<8}{_fmt_cell(default_results[i]):<10}{_fmt_cell(custom_results[i]):<11}")

    # Coverage: how many samples each rubric scored successfully.
    print("\nCoverage (samples scored successfully):")
    for name, results in [("built-in rubric", default_results), ("generated rubrics", custom_results)]:
        scored = sum(1 for result in results if isinstance(result, GraderScore))
        print(f"  {name:<18} {scored}/{len(SAMPLES)} samples")

    if not any("human_score" in sample for sample in SAMPLES):
        print("\nAdd 'human_score' labels to the samples to enable the agreement comparison.")
        return

    # Both correlations use the SAME subset: labeled samples where BOTH
    # rubrics returned a valid score. A difference between the two
    # correlations then cannot come from evaluating on different samples.
    shared = _shared_labeled_results(SAMPLES, default_results, custom_results)
    print("\n" + _pearson_note())
    print(f"  shared subset: {len(shared)}/{len(SAMPLES)} labeled samples scored by both rubrics")
    if not shared:
        print("  correlation with human labels: n/a (no labeled sample was scored by both rubrics)")
        return
    analyzer = CorrelationAnalyzer()
    dataset = [{"label": human} for human, _, _ in shared]
    for name, column in [("built-in rubric", 1), ("generated rubrics", 2)]:
        analysis = analyzer.analyze(dataset, [row[column] for row in shared])
        print(f"  {name:<18} correlation with human labels: {analysis.correlation:.3f}")
    print(
        "\nInterpretation: the variant with the higher correlation tracks human "
        "judgments more closely. Run this on a larger labeled sample of your own "
        "data before drawing conclusions."
    )


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL) before running.")
    else:
        asyncio.run(main())
