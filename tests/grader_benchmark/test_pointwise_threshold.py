"""The benchmark's verbosity does not affect pointwise scoring."""

import json

import pytest

from openjudge.grader_benchmark.benchmark import GraderBenchmark
from openjudge.graders.function_grader import FunctionGrader
from openjudge.graders.schema import GraderScore


@pytest.mark.asyncio
@pytest.mark.parametrize("verbose", [False, True])
async def test_evaluate_pointwise_uses_default_threshold(tmp_path, capsys, verbose):
    """Pass weak and strong scores through the public benchmark with both output modes."""

    async def grade(score: float) -> GraderScore:
        return GraderScore(name="fixture", score=score, reason="saved score")

    data = [
        {"id": "weak", "chosen": {"response": {"score": 0.25}}, "expected": "low"},
        {"id": "strong", "chosen": {"response": {"score": 0.75}}, "expected": "high"},
    ]
    (tmp_path / "pointwise.json").write_text(json.dumps(data), encoding="utf-8")
    benchmark = GraderBenchmark(
        grader_class=FunctionGrader,
        data_file="pointwise.json",
        eval_mode="pointwise",
        needs_model=False,
        grader_kwargs={"func": grade, "name": "fixture"},
    )

    result = await benchmark.evaluate(local_dir=str(tmp_path), verbose=verbose)

    assert result.status == "success"
    assert (result.correct, result.total) == (2, 2)
    assert [record["score"] for record in result.results] == [0.25, 0.75]
    assert ("[1/2]" in capsys.readouterr().out) is verbose
