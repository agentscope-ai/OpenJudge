#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rubric generation cookbook: decouple criteria generation from grading.

This cookbook shows how to use ``TaskBasedRubricGenerator`` on its own —
outside any specific grader — and pass the generated criteria through the
``rubrics`` parameter of a grader that renders them into its prompt
(``LLMGrader`` here; ``ImageCoherenceGrader`` accepts the same kind of list).

The key discipline for comparisons: generate ONE rubric from the shared task
description, then reuse it for every candidate response, so all candidates
are judged against the same criteria and their scores are directly
comparable.

Three-step pipeline:
    Step 1: generate_shared_rubric() - Generate criteria from the task description
    Step 2: build_rubric_grader() - Build an LLMGrader that renders the rubric
    Step 3: evaluate_candidates() - Grade every candidate with the same grader

Usage:
    task_description = "Customer support assistant for a parcel-tracking service"
    model_outputs = {
        "support_v1": "response from model 1",
        "support_v2": "response from model 2",
    }
    results = await evaluate_task(task_description, model_outputs)

For a packaged version of this flow, see ``SimpleRubricsGenerator`` in
``openjudge.generator.simple_rubric``, which bundles rubric generation and
LLMGrader construction behind a config object.
"""

import asyncio
from typing import Any, Dict, List

import fire
from loguru import logger

from openjudge.generator.iterative_rubric.query_rubric_generator import (
    POINTWISE_EVALUATION_TEMPLATE,
)
from openjudge.generator.simple_rubric.rubric_generator import TaskBasedRubricGenerator
from openjudge.graders.llm_grader import GraderMode, LLMGrader
from openjudge.graders.schema import GraderResult, GraderScore
from openjudge.models.base_chat_model import BaseChatModel
from openjudge.models.openai_chat_model import OpenAIChatModel
from openjudge.models.schema.prompt_template import LanguageEnum
from openjudge.runner.grading_runner import GraderConfig, GradingRunner

# Default example data for direct invocation
DEFAULT_TASK_DESCRIPTION = (
    "Customer support assistant for a parcel-tracking service. "
    "It answers questions about delivery status, delays, and lost parcels."
)
DEFAULT_TASK_QUERY = "Where is my parcel? It was supposed to arrive yesterday."
DEFAULT_MODEL_OUTPUTS = {
    "support_v1": (
        "Your parcel is delayed because the courier missed the scheduled pickup. "
        "It will arrive within 2 working days. You can track it anytime at the "
        "tracking page, and if it does not arrive by then, reply here and we "
        "will open an investigation for you."
    ),
    "support_v2": "The parcel is late. Check the tracking page.",
    "support_v3": (
        "I cannot see any order under your account. Could you tell me the "
        "order number? Also many parcels are delayed this week because of the "
        "weather, so it is probably fine."
    ),
}
DEFAULT_SAMPLE_QUERIES = [
    "Where is my parcel? It was supposed to arrive yesterday.",
    "The tracking page has not updated for three days.",
    "My parcel is marked as delivered but I never received it.",
]


async def generate_shared_rubric(
    model: BaseChatModel,
    task_description: str,
    scenario: str | None = None,
    sample_queries: List[str] | None = None,
) -> List[str]:
    """Step 1: Generate one rubric from the shared task description.

    ``TaskBasedRubricGenerator`` is used standalone here: it talks to the LLM
    before any grading happens, and its output is plain criteria strings that
    any ``rubrics``-aware grader can consume.

    Args:
        model: Language model used to generate the criteria.
        task_description: Description of the task shared by all candidates.
        scenario: Optional usage scenario for context.
        sample_queries: Optional representative queries for context.

    Returns:
        List of rubric strings, shared by every candidate response.
    """
    generator = TaskBasedRubricGenerator(
        model=model,
        task_description=task_description,
        scenario=scenario,
        language=LanguageEnum.EN,
    )
    rubrics = await generator.generate(sample_queries=sample_queries)
    logger.info("[Step 1] Generated {} shared rubrics".format(len(rubrics)))
    for item in rubrics:
        logger.info("  - {}".format(item))
    return rubrics


def build_rubric_grader(
    model: BaseChatModel,
    rubrics: List[str],
    task_description: str,
    min_score: int = 1,
    max_score: int = 5,
) -> LLMGrader:
    """Step 2: Build an LLMGrader that renders the generated rubric.

    The rubric is joined into criteria lines and passed through the
    ``rubrics`` keyword, which ``LLMGrader`` forwards to the
    ``POINTWISE_EVALUATION_TEMPLATE`` placeholders.

    Args:
        model: Language model used for grading.
        rubrics: Criteria generated in Step 1.
        task_description: Task description embedded in the prompt.
        min_score: Minimum score of the pointwise scale.
        max_score: Maximum score of the pointwise scale.

    Returns:
        LLMGrader configured with the shared rubric.
    """
    return LLMGrader(
        name="task_rubric_grader",
        mode=GraderMode.POINTWISE,
        model=model,
        rubrics="\n".join("- {}".format(item) for item in rubrics),
        language=LanguageEnum.EN,
        min_score=min_score,
        max_score=max_score,
        task_description_section="\n## Task Description\n{}\n".format(task_description),
        template=POINTWISE_EVALUATION_TEMPLATE,
    )


async def evaluate_candidates(
    grader: LLMGrader,
    task_query: str,
    model_outputs: Dict[str, str],
    max_concurrency: int = 10,
) -> List[GraderResult]:
    """Step 3: Grade every candidate with the same grader.

    All candidates go through one ``GradingRunner`` call with the SAME grader
    instance, so every response is judged against the same rubric.

    Args:
        grader: Grader built in Step 2.
        task_query: The query shared by all candidate responses.
        model_outputs: Mapping of candidate name to its response.
        max_concurrency: Maximum number of parallel grading calls.

    Returns:
        List of grader results, one per candidate.
    """
    dataset = [
        {
            "evaluation_data": {
                "query": task_query,
                "response": response,
                "candidate": name,
            },
            "metadata": {"candidate": name},
        }
        for name, response in model_outputs.items()
    ]

    runner = GradingRunner(
        grader_configs={
            "task_rubric": GraderConfig(
                grader=grader,
                mapper={
                    "query": "evaluation_data.query",
                    "response": "evaluation_data.response",
                },
            ),
        },
        max_concurrency=max_concurrency,
    )

    logger.info("[Step 3] Grading {} candidates with the shared rubric".format(len(dataset)))
    results = await runner.arun(dataset)
    return results["task_rubric"]


async def evaluate_task(
    task_description: str,
    model_outputs: Dict[str, str],
    task_query: str = DEFAULT_TASK_QUERY,
    scenario: str | None = None,
    sample_queries: List[str] | None = None,
    model: BaseChatModel | None = None,
    model_name: str = "qwen-max",
) -> Dict[str, Any]:
    """Orchestrate the pipeline: one rubric, then grade every candidate.

    Args:
        task_description: Description of the task shared by all candidates.
        model_outputs: Mapping of candidate name to its response.
        task_query: The query all candidates respond to.
        scenario: Optional usage scenario for the rubric generation.
        sample_queries: Optional representative queries for context.
        model: Language model for both generation and grading.
            Defaults to ``OpenAIChatModel(model=model_name)``.
        model_name: Model name used when ``model`` is not provided.

    Returns:
        Dict with the shared rubrics, per-candidate scores and rankings.
    """
    if model is None:
        model = OpenAIChatModel(model=model_name, temperature=0.1)

    rubrics = await generate_shared_rubric(
        model=model,
        task_description=task_description,
        scenario=scenario,
        sample_queries=sample_queries,
    )
    grader = build_rubric_grader(model=model, rubrics=rubrics, task_description=task_description)
    results = await evaluate_candidates(grader, task_query, model_outputs)

    scores = {}
    for sample, result in zip(model_outputs, results):
        if isinstance(result, GraderScore):
            scores[sample] = result.score
            logger.info("  {} -> score {}".format(sample, result.score))
    rankings = sorted(scores.items(), key=lambda item: item[1], reverse=True)

    return {
        "rubrics": rubrics,
        "scores": scores,
        "rankings": rankings,
        "results": results,
    }


def display_results(summary: Dict[str, Any]) -> None:
    """Print the shared rubric and the ranking of candidates."""
    print("\n=== Shared rubric (generated once, reused for every candidate) ===")
    for item in summary["rubrics"]:
        print("  - {}".format(item))
    print("\n=== Candidate ranking (same criteria for all) ===")
    for rank, (name, score) in enumerate(summary["rankings"], start=1):
        print("  {}. {} (score: {})".format(rank, name, score))


def main(
    model_name: str = "qwen-max",
) -> None:
    """Run the cookbook with the default example data.

    Requires an OpenAI-compatible API key in the environment.

    Args:
        model_name: Model name for rubric generation and grading.
    """
    summary = asyncio.run(
        evaluate_task(
            task_description=DEFAULT_TASK_DESCRIPTION,
            model_outputs=DEFAULT_MODEL_OUTPUTS,
            sample_queries=DEFAULT_SAMPLE_QUERIES,
            model_name=model_name,
        ),
    )
    display_results(summary)


if __name__ == "__main__":
    fire.Fire(main)
