# -*- coding: utf-8 -*-
"""
Test Tool Call Precision Recall Match Grader

Tests for the ToolCallPrecisionRecallMatchGrader class functionality.
"""

import pytest

from openjudge.graders.agent.tool.tool_call_precision_recall_match import (
    MetricType,
    ToolCallPrecisionRecallMatchGrader,
)


def test_tool_call_sequence_match_simple_grader_creation():
    """Test creating a ToolCallPrecisionRecallMatchGrader instance with default parameters."""
    grader = ToolCallPrecisionRecallMatchGrader()

    assert grader is not None
    assert grader.name == "tool_call_sequence_simple"
    assert grader.metric_type == MetricType.RECALL
    assert grader.match_arguments is False


def test_tool_call_sequence_match_simple_grader_precision_mode():
    """Test creating grader in precision mode."""
    grader = ToolCallPrecisionRecallMatchGrader(metric_type="precision")

    assert grader.metric_type == MetricType.PRECISION


def test_tool_call_sequence_match_simple_grader_recall_mode():
    """Test creating grader in recall mode."""
    grader = ToolCallPrecisionRecallMatchGrader(metric_type="recall")

    assert grader.metric_type == MetricType.RECALL


def test_tool_call_sequence_match_simple_grader_match_arguments():
    """Test creating grader with argument matching enabled."""
    grader = ToolCallPrecisionRecallMatchGrader(match_arguments=True)

    assert grader.match_arguments is True


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_both_empty():
    """Test with both empty tool call lists."""
    grader = ToolCallPrecisionRecallMatchGrader()

    result = await grader.aevaluate(tool_calls=[], reference_tool_calls=[])

    assert result is not None
    assert result.score == 1.0  # Both empty means perfect match


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_empty_predictions():
    """Test with empty predictions but non-empty reference."""
    grader = ToolCallPrecisionRecallMatchGrader(metric_type="recall")

    result = await grader.aevaluate(
        tool_calls=[],
        reference_tool_calls=[{"name": "search", "arguments": {}}],
    )

    assert result.score == 0.0  # Recall is 0 when nothing predicted


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_empty_reference():
    """Test with non-empty predictions but empty reference."""
    grader = ToolCallPrecisionRecallMatchGrader(metric_type="precision")

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": {}}],
        reference_tool_calls=[],
    )

    assert result.score == 0.0  # Precision is 0 when reference is empty


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_perfect_precision():
    """Test perfect precision - all predictions are correct."""
    grader = ToolCallPrecisionRecallMatchGrader(
        metric_type="precision",
        match_arguments=False,
    )

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": {}}],
        reference_tool_calls=[
            {"name": "search", "arguments": {}},
            {"name": "calculate", "arguments": {}},
        ],
    )

    # 1 correct out of 1 prediction = 1.0
    assert result.score == 1.0
    assert result.metadata["precision"] == 1.0


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_partial_precision():
    """Test partial precision - some predictions are wrong."""
    grader = ToolCallPrecisionRecallMatchGrader(
        metric_type="precision",
        match_arguments=False,
    )

    result = await grader.aevaluate(
        tool_calls=[
            {"name": "search", "arguments": {}},
            {"name": "wrong_tool", "arguments": {}},
        ],
        reference_tool_calls=[{"name": "search", "arguments": {}}],
    )

    # 1 correct out of 2 predictions = 0.5
    assert result.score == 0.5
    assert result.metadata["true_positives"] == 1
    assert result.metadata["total_predicted"] == 2


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_perfect_recall():
    """Test perfect recall - all references are found."""
    grader = ToolCallPrecisionRecallMatchGrader(
        metric_type="recall",
        match_arguments=False,
    )

    result = await grader.aevaluate(
        tool_calls=[
            {"name": "search", "arguments": {}},
            {"name": "calculate", "arguments": {}},
            {"name": "extra_tool", "arguments": {}},
        ],
        reference_tool_calls=[
            {"name": "search", "arguments": {}},
            {"name": "calculate", "arguments": {}},
        ],
    )

    # 2 correct out of 2 references = 1.0
    assert result.score == 1.0
    assert result.metadata["recall"] == 1.0


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_partial_recall():
    """Test partial recall - some references are missing."""
    grader = ToolCallPrecisionRecallMatchGrader(
        metric_type="recall",
        match_arguments=False,
    )

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": {}}],
        reference_tool_calls=[
            {"name": "search", "arguments": {}},
            {"name": "calculate", "arguments": {}},
        ],
    )

    # 1 correct out of 2 references = 0.5
    assert result.score == 0.5
    assert result.metadata["true_positives"] == 1
    assert result.metadata["total_reference"] == 2


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_loose_matching():
    """Test loose matching ignores argument differences."""
    grader = ToolCallPrecisionRecallMatchGrader(
        metric_type="precision",
        match_arguments=False,
    )

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": {"query": "different"}}],
        reference_tool_calls=[{"name": "search", "arguments": {"query": "original"}}],
    )

    # Names match, arguments ignored
    assert result.score == 1.0


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_strict_matching_mismatch():
    """Test strict matching requires same arguments."""
    grader = ToolCallPrecisionRecallMatchGrader(
        metric_type="precision",
        match_arguments=True,
    )

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": {"query": "different"}}],
        reference_tool_calls=[{"name": "search", "arguments": {"query": "original"}}],
    )

    # Names match but arguments differ
    assert result.score == 0.0


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_strict_matching_exact():
    """Test strict matching with same arguments."""
    grader = ToolCallPrecisionRecallMatchGrader(
        metric_type="precision",
        match_arguments=True,
    )

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": {"query": "test"}}],
        reference_tool_calls=[{"name": "search", "arguments": {"query": "test"}}],
    )

    # Both name and arguments match
    assert result.score == 1.0


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_function_wrapper_format():
    """Test function wrapper format: {"function": {"name": ..., "arguments": ...}}"""
    grader = ToolCallPrecisionRecallMatchGrader(match_arguments=False)

    result = await grader.aevaluate(
        tool_calls=[
            {"function": {"name": "search", "arguments": {"query": "test"}}},
        ],
        reference_tool_calls=[{"name": "search", "arguments": {}}],
    )

    assert result.score == 1.0


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_tool_call_wrapper_format():
    """Test tool_call wrapper format: {"tool_call": {"function": {...}}}"""
    grader = ToolCallPrecisionRecallMatchGrader(match_arguments=False)

    result = await grader.aevaluate(
        tool_calls=[
            {
                "tool_call": {
                    "function": {"name": "search", "arguments": {"query": "test"}},
                },
            },
        ],
        reference_tool_calls=[{"name": "search", "arguments": {}}],
    )

    assert result.score == 1.0


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_json_string_arguments():
    """Test arguments as JSON string."""
    grader = ToolCallPrecisionRecallMatchGrader(
        metric_type="precision",
        match_arguments=True,
    )

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": '{"query": "test"}'}],
        reference_tool_calls=[{"name": "search", "arguments": {"query": "test"}}],
    )

    assert result.score == 1.0


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_duplicate_predictions():
    """Test handling duplicate predictions."""
    grader = ToolCallPrecisionRecallMatchGrader(
        metric_type="precision",
        match_arguments=False,
    )

    result = await grader.aevaluate(
        tool_calls=[
            {"name": "search", "arguments": {}},
            {"name": "search", "arguments": {}},
        ],
        reference_tool_calls=[{"name": "search", "arguments": {}}],
    )

    # 1 match out of 2 predictions = 0.5
    assert result.score == 0.5
    assert result.metadata["true_positives"] == 1


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_duplicate_references():
    """Test handling duplicate references."""
    grader = ToolCallPrecisionRecallMatchGrader(
        metric_type="recall",
        match_arguments=False,
    )

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": {}}],
        reference_tool_calls=[
            {"name": "search", "arguments": {}},
            {"name": "search", "arguments": {}},
        ],
    )

    # 1 match out of 2 references = 0.5
    assert result.score == 0.5
    assert result.metadata["true_positives"] == 1


@pytest.mark.asyncio
async def test_tool_call_sequence_match_simple_grader_metadata_fields():
    """Test that all expected metadata fields are present."""
    grader = ToolCallPrecisionRecallMatchGrader(
        metric_type="precision",
        match_arguments=True,
    )

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": {"query": "test"}}],
        reference_tool_calls=[{"name": "search", "arguments": {"query": "test"}}],
    )

    assert "metric_type" in result.metadata
    assert "match_arguments" in result.metadata
    assert "precision" in result.metadata
    assert "recall" in result.metadata
    assert "true_positives" in result.metadata
    assert "total_predicted" in result.metadata
    assert "total_reference" in result.metadata


def test_tool_call_sequence_match_simple_grader_get_metadata():
    """Test that get_metadata returns a dictionary."""
    metadata = ToolCallPrecisionRecallMatchGrader.get_metadata()

    assert isinstance(metadata, dict)
    assert "description" in metadata
    assert "parameters" in metadata
    assert "score_range" in metadata


@pytest.mark.asyncio
async def test_unparseable_arguments_do_not_match_each_other():
    """Different malformed JSON arguments must not compare equal in strict mode.

    Both sides used to normalize to empty arguments, so any two calls with
    different unparseable text matched exactly.
    """
    grader = ToolCallPrecisionRecallMatchGrader(metric_type="precision", match_arguments=True)

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": "{'query': 'alpha'}"}],
        reference_tool_calls=[{"name": "search", "arguments": '{"query": "beta"'}],
    )

    assert result.score == 0.0


@pytest.mark.asyncio
async def test_identical_unparseable_arguments_still_match():
    """Identical raw malformed text still matches itself in strict mode."""
    grader = ToolCallPrecisionRecallMatchGrader(metric_type="precision", match_arguments=True)

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": "{'query': 'alpha'}"}],
        reference_tool_calls=[{"name": "search", "arguments": "{'query': 'alpha'}"}],
    )

    assert result.score == 1.0
    # the parse failure is visible in metadata instead of being silent
    assert result.metadata["reference_tools"][0]["arguments"] == "{'query': 'alpha'}"


@pytest.mark.asyncio
async def test_unparseable_arguments_do_not_match_valid_json():
    """An unparseable call does not match a valid-JSON call with the same tool."""
    grader = ToolCallPrecisionRecallMatchGrader(metric_type="precision", match_arguments=True)

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": "{'query': 'alpha'}"}],
        reference_tool_calls=[{"name": "search", "arguments": '{"query": "alpha"}'}],
    )

    assert result.score == 0.0


@pytest.mark.asyncio
async def test_unparseable_arguments_do_not_match_marker_shaped_object():
    """Malformed text must not match a valid object with the marker's shape.

    The parse status lives in the UnparseableArguments type, not in a key
    inside the argument object, so a valid user-supplied object can never
    collide with the representation of unparseable arguments (review
    follow-up).
    """
    grader = ToolCallPrecisionRecallMatchGrader(metric_type="precision", match_arguments=True)

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": "not JSON"}],
        reference_tool_calls=[
            {"name": "search", "arguments": {"__unparseable_arguments__": "not JSON"}},
        ],
    )

    assert result.score == 0.0


@pytest.mark.asyncio
async def test_identical_marker_shaped_objects_still_match():
    """Two identical valid marker-shaped objects still match each other."""
    grader = ToolCallPrecisionRecallMatchGrader(metric_type="precision", match_arguments=True)

    result = await grader.aevaluate(
        tool_calls=[{"name": "search", "arguments": {"__unparseable_arguments__": "not JSON"}}],
        reference_tool_calls=[
            {"name": "search", "arguments": {"__unparseable_arguments__": "not JSON"}},
        ],
    )

    assert result.score == 1.0
