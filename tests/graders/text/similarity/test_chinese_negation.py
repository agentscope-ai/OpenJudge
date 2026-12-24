# -*- coding: utf-8 -*-
"""Chinese negations change the meaning of an answer, so they must affect the score."""

import pytest

from openjudge.graders.text.similarity import SimilarityGrader
from openjudge.graders.text.string_match import StringMatchGrader

NEGATED_RESPONSES = [
    # "He agrees with this plan" / "He does not agree with this plan"
    ("他同意这个方案", "他不同意这个方案"),
    # "The server supports this feature" / "The server does not support this feature"
    ("服务器支持该功能", "服务器没有支持该功能"),
    # "The system updated the data" / "The system did not update the data"
    ("系统更新数据", "系统没更新数据"),
]


@pytest.mark.unit
@pytest.mark.asyncio
class TestChineseNegation:
    @pytest.mark.parametrize("algorithm", ["f1_score", "jaccard", "cosine", "sentence_bleu"])
    @pytest.mark.parametrize("affirmative, negated", NEGATED_RESPONSES)
    async def test_negation_lowers_similarity(self, algorithm, affirmative, negated):
        grader = SimilarityGrader(algorithm=algorithm)

        same = await grader.aevaluate(reference_response=affirmative, response=affirmative)
        opposite = await grader.aevaluate(reference_response=affirmative, response=negated)

        assert opposite.score < same.score

    @pytest.mark.parametrize("affirmative, negated", NEGATED_RESPONSES)
    async def test_word_overlap_reports_missing_negation(self, affirmative, negated):
        grader = StringMatchGrader(algorithm="word_overlap")

        result = await grader.aevaluate(reference_response=negated, response=affirmative)

        assert result.score < 1.0

    async def test_other_stopwords_are_still_ignored(self):
        grader = SimilarityGrader(algorithm="f1_score")

        result = await grader.aevaluate(reference_response="系统更新数据", response="系统更新了数据")

        assert result.score == pytest.approx(1.0)
