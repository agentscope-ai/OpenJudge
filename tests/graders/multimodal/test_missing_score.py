# -*- coding: utf-8 -*-
"""
A judge reply without a score is an error, not a neutral 3.0.

Every judge reply is canned, no model is called. Expected scores are worked out by hand.
"""

import json
import math

import httpx
import pytest

from openjudge.evaluation_strategy import (
    AverageEvaluationStrategy,
    VotingEvaluationStrategy,
)
from openjudge.graders.multimodal import (
    ImageCoherenceGrader,
    ImageHelpfulnessGrader,
    TextToImageGrader,
)
from openjudge.graders.multimodal._internal import MLLMImage
from openjudge.graders.schema import GraderError, GraderScore
from openjudge.models.base_chat_model import BaseChatModel
from openjudge.models.openai_chat_model import OpenAIChatModel
from openjudge.models.schema.oai.response import ChatResponse
from openjudge.runner.grading_runner import GradingRunner

pytestmark = pytest.mark.unit

MISSING = {"reason": "The chart shows web traffic, not Q3 revenue."}
CHART = "https://example.com/q3_revenue.png"
TABLE = "https://example.com/region_table.png"
PHOTO = "https://example.com/team_photo.png"
PROMPT = "A red bicycle leaning on a brick wall"

IMAGE_TEXT_GRADERS = [ImageCoherenceGrader, ImageHelpfulnessGrader]
ALL_GRADERS = IMAGE_TEXT_GRADERS + [TextToImageGrader]


def verdict(score):
    """Return a judge reply that has a score."""
    return {"score": score, "reason": "canned"}


class CannedJudge(BaseChatModel):
    """Gives each call the next reply queued for the first key found in its request."""

    # Shared by reference, because graders with a strategy are deep-copied per call
    _queues = {}

    def __init__(self, replies):
        super().__init__(model="canned", stream=False)
        self.key = id(self)
        self._queues[self.key] = {key: list(queue) for key, queue in replies.items()}

    async def achat(self, *args, **kwargs):
        request = str(kwargs["messages"])
        queue = next(queue for key, queue in self._queues[self.key].items() if key in request)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResponse(role="assistant", content="", parsed=reply)


def report(*urls):
    """Return a report with one image per URL."""
    content = ["Revenue grew 25% in Q3."]
    for url in urls:
        content += [MLLMImage(url=url), "Growth came from new products."]
    return content


async def grade(grader_class, *replies, strategy=None):
    """Grade one report image, one attempt per reply."""
    grader = grader_class(model=CannedJudge({CHART: replies}), strategy=strategy)
    return await grader.aevaluate(response=report(CHART))


async def grade_generated(semantic, perceptual, strategy=None):
    """Grade a generated image; only the semantic request contains the prompt."""
    judge = CannedJudge({PROMPT: semantic, CHART: perceptual})
    return await TextToImageGrader(model=judge, strategy=strategy).aevaluate(
        query=PROMPT, response=MLLMImage(url=CHART)
    )


def assert_missing_score(result, reason=MISSING["reason"]):
    """Check for an error that says the score is missing and keeps the judge's reason."""
    assert isinstance(result, GraderError)
    assert "missing a score" in result.error
    assert result.reason == reason


@pytest.mark.parametrize("grader_class", IMAGE_TEXT_GRADERS)
class TestImageTextGraders:
    """ImageCoherenceGrader and ImageHelpfulnessGrader."""

    @pytest.mark.parametrize(
        "reply, reason",
        [
            ({}, ""),
            (MISSING, MISSING["reason"]),
            ({"evaluation": verdict(1)}, ""),
            ({"score": None, "reason": "Cannot tell"}, "Cannot tell"),
        ],
        ids=["empty", "reason only", "nested score", "null score"],
    )
    async def test_missing_score_is_an_error(self, grader_class, reply, reason):
        assert_missing_score(await grade(grader_class, reply), reason)

    @pytest.mark.parametrize("score", [0, 1, 3, 3.0, 5])
    async def test_real_score_is_kept(self, grader_class, score):
        result = await grade(grader_class, verdict(score))
        assert isinstance(result, GraderScore)
        assert result.score == score

    async def test_one_of_three_images_without_a_score(self, grader_class):
        """5, missing, 4 is neither 4.0 (missing read as 3) nor 4.5 (image dropped)."""
        judge = CannedJudge({CHART: [verdict(5)], TABLE: [MISSING], PHOTO: [verdict(4)]})
        result = await grader_class(model=judge).aevaluate(response=report(CHART, TABLE, PHOTO))
        assert_missing_score(result)

    async def test_one_of_two_images_with_a_failed_call(self, grader_class):
        """Control: a failed call for one image already fails the whole response."""
        judge = CannedJudge({CHART: [verdict(5)], TABLE: [TimeoutError("judge timeout")]})
        result = await grader_class(model=judge).aevaluate(response=report(CHART, TABLE))
        assert isinstance(result, GraderError)
        assert "judge timeout" in result.error

    async def test_three_images_with_scores(self, grader_class):
        """(5 + 0 + 4) / 3 = 3: a real 0 counts."""
        judge = CannedJudge({CHART: [verdict(5)], TABLE: [verdict(0)], PHOTO: [verdict(4)]})
        result = await grader_class(model=judge).aevaluate(response=report(CHART, TABLE, PHOTO))
        assert result.score == 3.0
        assert result.metadata["individual_scores"] == [5, 0, 4]

    @pytest.mark.parametrize(
        "strategy, replies, expected",
        [
            (AverageEvaluationStrategy(3), [verdict(5), MISSING, verdict(4)], 4.5),
            (AverageEvaluationStrategy(3), [verdict(5), MISSING, verdict(0)], 2.5),
            (AverageEvaluationStrategy(3), [verdict(5), verdict(3), verdict(4)], 4.0),
            (VotingEvaluationStrategy(3), [MISSING, verdict(2), MISSING], 2.0),
            (VotingEvaluationStrategy(3), [MISSING, verdict(0), MISSING], 0.0),
            (VotingEvaluationStrategy(3), [verdict(3), verdict(2), verdict(3)], 3.0),
        ],
        ids=["average", "average, real 0", "average, real 3", "vote", "vote, real 0", "vote, real 3"],
    )
    async def test_strategy_skips_attempts_without_a_score(self, grader_class, strategy, replies, expected):
        assert (await grade(grader_class, *replies, strategy=strategy)).score == expected

    async def test_strategy_with_two_images(self, grader_class):
        """Attempt 1 lacks a score for one image; attempts 2 and 3 give 4.5 and 4, so 4.25."""
        judge = CannedJudge({CHART: [verdict(5), verdict(5), verdict(4)], TABLE: [MISSING, verdict(4), verdict(4)]})
        grader = grader_class(model=judge, strategy=AverageEvaluationStrategy(3))
        assert (await grader.aevaluate(response=report(CHART, TABLE))).score == 4.25

    @pytest.mark.parametrize("strategy", [AverageEvaluationStrategy(2), VotingEvaluationStrategy(2)])
    async def test_no_attempt_has_a_score(self, grader_class, strategy):
        """The runner reports an error when every attempt lacks a score."""
        grader = grader_class(model=CannedJudge({CHART: [MISSING, MISSING]}), strategy=strategy)
        results = await GradingRunner({"image": grader}, show_progress=False).arun([{"response": report(CHART)}])
        assert isinstance(results["image"][0], GraderError)

    async def test_runner_keeps_the_error(self, grader_class):
        """In a batch, only the sample without a score is an error."""
        grader = grader_class(model=CannedJudge({CHART: [verdict(3)], TABLE: [MISSING], PHOTO: [verdict(0)]}))
        samples = [{"response": report(url)} for url in (CHART, TABLE, PHOTO)]
        first, second, third = (await GradingRunner({"image": grader}, show_progress=False).arun(samples))["image"]
        assert first.score == 3
        assert_missing_score(second)
        assert third.score == 0


class TestTextToImageGrader:
    """The semantic and the perceptual call can each lack a score."""

    @pytest.mark.parametrize(
        "semantic, perceptual",
        [
            (MISSING, verdict([4, 2])),
            (verdict(5), MISSING),
            (MISSING, MISSING),
            ({"score": [], **MISSING}, verdict([4, 2])),
            (verdict(5), {"score": [], **MISSING}),
            (verdict(5), {"score": [4], **MISSING}),
            (verdict(5), {"score": [4, None], **MISSING}),
        ],
        ids=[
            "semantic",
            "perceptual",
            "both",
            "semantic empty list",
            "perceptual empty list",
            "perceptual one of two",
            "perceptual null",
        ],
    )
    async def test_missing_score_is_an_error(self, semantic, perceptual):
        assert_missing_score(await grade_generated([semantic], [perceptual]))

    @pytest.mark.parametrize(
        "semantic, perceptual, expected",
        [
            (5, [5, 5], 5.0),
            (2, [5, 2], 2.0),  # sqrt(2 * 2)
            (3, [3, 3], 3.0),
            ([4], [4, 1], 2.0),  # sqrt(4 * 1)
            (4, 4, 4.0),  # one perceptual number stands for both values
            (1, [1, 1], 1.0),
            (0, [5, 5], 1.0),  # sqrt(0) is raised to the lowest score, 1
        ],
    )
    async def test_real_score_is_kept(self, semantic, perceptual, expected):
        result = await grade_generated([verdict(semantic)], [verdict(perceptual)])
        assert isinstance(result, GraderScore)
        assert math.isclose(result.score, expected)

    @pytest.mark.parametrize(
        "strategy, semantic, perceptual, expected",
        [
            # A complete attempt gives sqrt(5 * 5) = 5, sqrt(4 * 4) = 4 or sqrt(2 * 2) = 2
            (
                AverageEvaluationStrategy(3),
                [verdict(5), MISSING, verdict(4)],
                [verdict(5), verdict(5), verdict(4)],
                4.5,
            ),
            (
                AverageEvaluationStrategy(3),
                [verdict(5), verdict(5), verdict(4)],
                [verdict(5), MISSING, verdict(4)],
                4.5,
            ),
            (AverageEvaluationStrategy(2), [verdict(5), verdict(4)], [{"score": [5]}, verdict([4, 4])], 4.0),
            (VotingEvaluationStrategy(3), [verdict(2), verdict(3), verdict(3)], [verdict(2), MISSING, MISSING], 2.0),
        ],
        ids=["average, semantic", "average, perceptual", "average, one of two", "vote, perceptual"],
    )
    async def test_strategy_skips_attempts_without_a_score(self, strategy, semantic, perceptual, expected):
        result = await grade_generated(semantic, perceptual, strategy)
        assert math.isclose(result.score, expected)


@pytest.mark.parametrize("grader_class", ALL_GRADERS)
@pytest.mark.parametrize(
    "content, expected",
    [
        ("{}", None),
        (json.dumps(MISSING), None),
        (json.dumps({"evaluation": verdict(1)}), None),
        ("4", None),
        (None, None),
        (json.dumps(verdict(3)), 3.0),
        (json.dumps(verdict(1)), 1.0),
    ],
    ids=["empty", "reason only", "nested score", "bare number", "no content", "real 3", "real 1"],
)
async def test_reply_text_through_the_chat_model(grader_class, content, expected):
    """The same rule holds for reply text parsed by OpenAIChatModel in json_object mode."""

    def respond(_request):
        message = {"role": "assistant", "content": content}
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        body = {"id": "1", "object": "chat.completion", "created": 0, "model": "qwen-vl-max", "choices": [choice]}
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = OpenAIChatModel(
            model="qwen-vl-max", api_key="test", base_url="http://judge.test/v1", client_args={"http_client": client}
        )
        grader = grader_class(model=model)
        if grader_class is TextToImageGrader:
            result = await grader.aevaluate(query=PROMPT, response=MLLMImage(url=CHART))
        else:
            result = await grader.aevaluate(response=report(CHART))

    if expected is None:
        assert isinstance(result, GraderError)
        assert "missing a score" in result.error
    else:
        assert result.score == expected
