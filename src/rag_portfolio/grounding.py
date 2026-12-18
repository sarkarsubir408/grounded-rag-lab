"""M7 claim-level grounding prototype (deterministic lexical baseline).

This is NOT semantic proof of support. It measures token containment between
a claim and its cited source text as a cheap, reproducible baseline that can
flag likely-unsupported claims for human/model review. Paraphrases with low
lexical overlap will be flagged even when semantically supported, and
lexically similar but contradictory text may pass. Keep citation existence
validation separate from this correctness/completeness estimate.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from .retrieval import tokenize

_CITATION = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_STOP = frozenset(
    ["a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "to", "in", "on", "for", "and", "or", "with", "as", "by", "at", "from", "it", "its", "this", "that"]
)


@dataclass(frozen=True)
class ClaimAssessment:
    claim: str
    citation_ids: tuple[str, ...]
    supported_citation_ids: tuple[str, ...]
    unknown_citation_ids: tuple[str, ...]
    best_overlap: float
    supported: bool
    reason: str


def split_claims(answer: str) -> list[str]:
    """Split an answer into sentence-like claims, dropping empty fragments."""
    claims = []
    for part in _SENTENCE.split(answer.strip()):
        if claims and _CITATION.match(part):
            # A citation immediately after sentence punctuation belongs to that sentence.
            prefix = re.match(r"(?:\[[A-Za-z0-9_.:-]+\]\s*)+", part)
            claims[-1] += " " + prefix[0].strip()
            part = part[prefix.end():]
        if tokenize(_CITATION.sub("", part)):
            claims.append(part.strip())
    return claims


def lexical_overlap(claim: str, source_text: str) -> float:
    """Fraction of claim content tokens present in source (containment)."""
    claim_tokens = {t for t in tokenize(_CITATION.sub("", claim)) if t not in _STOP}
    if not claim_tokens:
        return 0.0
    source_tokens = set(tokenize(source_text))
    return len(claim_tokens & source_tokens) / len(claim_tokens)


def assess_claims(
    answer: str,
    sources: Mapping[str, str],
    *,
    overlap_threshold: float = 0.5,
) -> dict[str, object]:
    """Assess citation correctness/completeness with the lexical baseline.

    citation_correctness = supported / all distinct claim-source links (None if none)
    citation_completeness = supported claims / all claims (None if no claims)
    A claim is supported iff at least one cited source exists and its lexical
    overlap >= overlap_threshold. Unknown citation IDs are never supported.
    """
    if not 0.0 <= overlap_threshold <= 1.0:
        raise ValueError("overlap_threshold must be within [0, 1]")
    assessments: list[ClaimAssessment] = []
    for claim in split_claims(answer):
        citation_ids = tuple(dict.fromkeys(_CITATION.findall(claim)))
        unknown = tuple(cid for cid in citation_ids if cid not in sources)
        overlaps = {
            cid: lexical_overlap(claim, sources[cid])
            for cid in citation_ids
            if cid in sources
        }
        supported_ids = tuple(
            cid for cid, ov in overlaps.items() if ov >= overlap_threshold
        )
        best = max(overlaps.values(), default=0.0)
        if supported_ids:
            reason = "cited source meets lexical-overlap threshold (baseline only)"
        elif not citation_ids:
            reason = "no citation"
        elif unknown and len(unknown) == len(citation_ids):
            reason = "all cited source IDs unknown"
        else:
            reason = "cited source below lexical-overlap threshold"
        assessments.append(
            ClaimAssessment(
                claim=claim,
                citation_ids=citation_ids,
                supported_citation_ids=supported_ids,
                unknown_citation_ids=unknown,
                best_overlap=best,
                supported=bool(supported_ids),
                reason=reason,
            )
        )
    total_citations = sum(len(a.citation_ids) for a in assessments)
    supported_citations = sum(len(a.supported_citation_ids) for a in assessments)
    return {
        "method": "deterministic lexical-overlap baseline; not semantic proof",
        "overlap_threshold": overlap_threshold,
        "claims": assessments,
        "unsupported_claims": [a for a in assessments if not a.supported],
        "citation_correctness": (
            supported_citations / total_citations if total_citations else None
        ),
        "citation_completeness": (
            sum(a.supported for a in assessments) / len(assessments)
            if assessments
            else None
        ),
    }
