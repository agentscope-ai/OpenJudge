# -*- coding: utf-8 -*-
"""Offline tests for reference verification across sources."""

from unittest.mock import Mock, patch

import pytest

from cookbooks.ref_hallucination_arena.schema import (
    MatchDetail,
    Reference,
    VerificationResult,
    VerificationStatus,
)
from cookbooks.ref_hallucination_arena.verifiers import CompositeVerifier

pytestmark = pytest.mark.unit

REF = Reference(title="Synthetic orbital archives")
ERROR = VerificationResult(reference=REF, status=VerificationStatus.ERROR)
MISS = VerificationResult(reference=REF, status=VerificationStatus.NOT_FOUND)
PARTIAL = VerificationResult(
    reference=REF, status=VerificationStatus.NOT_FOUND, match_detail=MatchDetail(title_exact=True)
)
MATCH = VerificationResult(reference=REF, status=VerificationStatus.VERIFIED)


@pytest.mark.parametrize(
    "outcomes, expected",
    [
        ([ERROR, ERROR], ERROR),
        ([RuntimeError(), ERROR], ERROR),
        ([RuntimeError()], ERROR),
        ([MISS, MISS], MISS),
        ([ERROR, MISS], MISS),
        ([MISS, RuntimeError()], MISS),
        ([ERROR, PARTIAL], PARTIAL),
        ([ERROR, PARTIAL, MATCH], MATCH),
        ([], MISS),
    ],
)
def test_composite_lookup_precedence(outcomes, expected):
    sources = ("crossref", "arxiv", "pubmed")
    clients = {name: Mock(verify=Mock(side_effect=[outcome])) for name, outcome in zip(sources, outcomes)}
    with CompositeVerifier() as verifier, patch.dict(verifier._verifiers, clients, clear=True):
        result = verifier.verify(REF)

    assert result.status == expected.status
    assert result.match_detail == expected.match_detail
