# -*- coding: utf-8 -*-
"""Offline regression tests for rubric generator configs and base LLMGraderGenerator."""

from unittest.mock import AsyncMock, patch

import pytest

from openjudge.generator.iterative_rubric.generator import (
    IterativeListwiseRubricsGeneratorConfig,
    IterativePointwiseRubricsGeneratorConfig,
    IterativeRubricsGenerator,
)
from openjudge.generator.iterative_rubric.query_rubric_generator import (
    LISTWISE_EVALUATION_TEMPLATE,
    POINTWISE_EVALUATION_TEMPLATE,
)
from openjudge.generator.llm_grader_generator import (
    LLMGraderGenerator,
    LLMGraderGeneratorConfig,
)
from openjudge.graders.llm_grader import LLMGrader
from openjudge.graders.schema import GraderMode, GraderScore
from openjudge.models.base_chat_model import BaseChatModel
from openjudge.models.openai_chat_model import OpenAIChatModel
from openjudge.models.schema.oai.response import ChatResponse
from openjudge.models.schema.prompt_template import LanguageEnum

pytestmark = pytest.mark.unit


class _StubChatModel(BaseChatModel):
    """Minimal offline chat model returning a canned score."""

    def __init__(self) -> None:
        super().__init__(model="stub-model", stream=False)

    async def achat(self, *args, **kwargs) -> ChatResponse:
        return ChatResponse(
            role="assistant",
            content='{"score": 1, "reason": "ok"}',
            parsed={"score": 1, "reason": "ok"},
        )


class _CustomLLMGraderGenerator(LLMGraderGenerator):
    """Concrete subclass to exercise LLMGraderGenerator.generate()."""

    async def _generate_rubrics(self, dataset, **kwargs) -> str:
        return "1. Check factual accuracy"


@pytest.mark.parametrize(
    "config_cls",
    [IterativePointwiseRubricsGeneratorConfig, IterativeListwiseRubricsGeneratorConfig],
)
def test_iterative_configs_convert_dict_model(config_cls) -> None:
    """Pointwise and listwise iterative configs must run parent __post_init__ for dict models."""
    with patch("openjudge.generator.iterative_rubric.generator.OpenAIChatModel") as mock_model_cls:
        mock_instance = mock_model_cls.return_value
        config = config_cls(
            grader_name="test_grader",
            model={"model": "local-test-model", "api_key": "test-key"},
        )

    mock_model_cls.assert_called_once_with(model="local-test-model", api_key="test-key")
    assert config.model is mock_instance


@pytest.mark.asyncio
async def test_iterative_pointwise_generator_with_dict_model_calls_model_achat() -> None:
    """IterativeRubricsGenerator built from a dict model config must not fail with dict AttributeError."""
    stub_model = _StubChatModel()
    with patch("openjudge.generator.iterative_rubric.generator.OpenAIChatModel", return_value=stub_model):
        config = IterativePointwiseRubricsGeneratorConfig(
            grader_name="dict_pointwise",
            model={"model": "local-test-model", "api_key": "test-key"},
            language=LanguageEnum.EN,
            max_retries=1,
            max_epochs=1,
        )

    assert isinstance(config.model, OpenAIChatModel) or config.model is stub_model
    generator = IterativeRubricsGenerator(config)
    with patch.object(
        config.model,
        "achat",
        new=AsyncMock(
            side_effect=[
                ChatResponse(role="assistant", content="", parsed={"rubrics": ["Be accurate"], "reason": "init"}),
                ChatResponse(role="assistant", content="", parsed={"score": 1, "reason": "match"}),
            ],
        ),
    ):
        grader = await generator.generate(
            [{"query": "What is 2+2?", "response": "4", "label_score": 1}],
        )

    assert isinstance(grader, LLMGrader)
    assert grader.kwargs["rubrics"] == "1. Be accurate"


@pytest.mark.asyncio
async def test_base_llm_grader_generator_uses_default_template_when_prompt_omitted() -> None:
    """LLMGraderGenerator.generate() must fall back to default mode template when custom_evaluation_prompt is None."""
    model = _StubChatModel()
    generator = _CustomLLMGraderGenerator(
        LLMGraderGeneratorConfig(
            grader_name="custom_pointwise",
            model=model,
            grader_mode=GraderMode.POINTWISE,
        ),
    )

    grader = await generator.generate([{"query": "q", "response": "r"}])

    assert isinstance(grader, LLMGrader)
    assert grader.template is POINTWISE_EVALUATION_TEMPLATE
    result = await grader.aevaluate(query="What is 2+2?", response="4")
    assert isinstance(result, GraderScore)
    assert result.score == 1.0


@pytest.mark.asyncio
async def test_base_llm_grader_generator_uses_listwise_default_template_and_preserves_custom_prompt() -> None:
    """Listwise mode selects LISTWISE_EVALUATION_TEMPLATE while custom prompts remain honored."""
    model = _StubChatModel()
    listwise_gen = _CustomLLMGraderGenerator(
        LLMGraderGeneratorConfig(
            grader_name="custom_listwise",
            model=model,
            grader_mode=GraderMode.LISTWISE,
        ),
    )
    listwise_grader = await listwise_gen.generate([{"query": "q", "responses": ["a", "b"]}])
    assert listwise_grader.template is LISTWISE_EVALUATION_TEMPLATE

    custom_gen = _CustomLLMGraderGenerator(
        LLMGraderGeneratorConfig(
            grader_name="custom_prompt_grader",
            model=model,
            grader_mode=GraderMode.POINTWISE,
            custom_evaluation_prompt=POINTWISE_EVALUATION_TEMPLATE,
        ),
    )
    custom_grader = await custom_gen.generate([{"query": "q", "response": "r"}])
    assert custom_grader.template is POINTWISE_EVALUATION_TEMPLATE
