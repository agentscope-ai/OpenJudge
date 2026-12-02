# -*- coding: utf-8 -*-
"""Checkpoint behavior of the Auto Arena evaluation pipeline."""

from unittest.mock import AsyncMock

import pytest

from cookbooks.auto_arena.auto_arena_pipeline import AutoArenaPipeline
from cookbooks.auto_arena.response_collector import ResponseCollector
from cookbooks.auto_arena.schema import (
    AutoArenaConfig,
    GeneratedQuery,
    OpenAIEndpoint,
    OutputConfig,
    TaskConfig,
)
from openjudge.graders.schema import GraderScore
from openjudge.runner.grading_runner import GradingRunner


@pytest.mark.unit
@pytest.mark.asyncio
async def test_fresh_run_rejudges_comparisons_in_existing_output_directory(tmp_path, monkeypatch):
    endpoint = OpenAIEndpoint(base_url="http://localhost", api_key="test", model="test")
    config = AutoArenaConfig(
        task=TaskConfig(description="Compare answers"),
        target_endpoints={"alpha": endpoint, "beta": endpoint},
        judge_endpoint=endpoint,
        output=OutputConfig(output_dir=str(tmp_path)),
    )
    queries = [GeneratedQuery(query="Question")]
    rubrics = ["Prefer the clearer answer"]
    collect = AsyncMock(return_value=[{"query": "Question", "responses": {"alpha": "A", "beta": "B"}}])
    monkeypatch.setattr(ResponseCollector, "collect", collect)
    # Each query is judged in both presentation orders.
    judge = AsyncMock(
        side_effect=[
            {"pairwise": [GraderScore(name="judge", score=score, reason="test") for score in scores]}
            for scores in [(1.0, 0.0), (0.0, 1.0)]
        ]
    )
    monkeypatch.setattr(GradingRunner, "arun", judge)

    first = await AutoArenaPipeline(config).evaluate(queries=queries, rubrics=rubrics)
    resumed = await AutoArenaPipeline(config).evaluate(queries=queries, rubrics=rubrics)
    assert first.best_pipeline == resumed.best_pipeline == "alpha"
    judge.assert_awaited_once()
    collect.assert_awaited_once()

    fresh = await AutoArenaPipeline(config, resume=False).evaluate(queries=queries, rubrics=rubrics)
    assert collect.await_count == 2
    assert judge.await_count == 2
    assert fresh.best_pipeline == "beta"

    # If a fresh run stops before writing its judgments, resuming it must not resurrect the previous winner.
    judge.side_effect = RuntimeError("judge unavailable")
    with pytest.raises(RuntimeError, match="judge unavailable"):
        await AutoArenaPipeline(config, resume=False).evaluate(queries=queries, rubrics=rubrics)
    judge.side_effect = None
    judge.return_value = {"pairwise": [GraderScore(name="judge", score=s, reason="retry") for s in (1.0, 0.0)]}
    retried = await AutoArenaPipeline(config).evaluate(queries=queries, rubrics=rubrics)
    assert retried.best_pipeline == "alpha"
