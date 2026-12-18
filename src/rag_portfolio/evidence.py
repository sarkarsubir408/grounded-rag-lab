"""Evidence-coverage evaluation (Master Prompt Milestone 1 layer).

Retrieving relevant chunks does not guarantee every required fact is
supported. This module measures fact-level coverage separately from
chunk-level retrieval metrics:

    Evidence Recall = supported required facts / total required facts

Rules:
- Repeated evidence never increases coverage (set semantics).
- A fact may have alternative support groups; it is supported when ANY
  group is fully retrieved. A group with several passages models
  multi-passage evidence: ALL passages in the group are required.
- Unanswerable questions and questions with no required facts are
  evaluated separately: recall is None, never silently 0 or 1.
- Labels are human-owned. Fixtures shipped with this module are DRAFT
  and must not be treated as human-reviewed ground truth.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

EvidenceRef = tuple[str, str]  # (document_id, passage_id)


@dataclass(frozen=True)
class RequiredFact:
    fact_id: str
    description: str
    # Each inner tuple is one sufficient support group. Alternative
    # evidence = several groups; multi-passage evidence = one group
    # containing several refs, all of which must be retrieved.
    support_groups: tuple[tuple[EvidenceRef, ...], ...]

    def __post_init__(self) -> None:
        if not self.fact_id:
            raise ValueError("RequiredFact.fact_id must be non-empty.")
        if not self.support_groups or any(not g for g in self.support_groups):
            raise ValueError(f"Fact {self.fact_id} needs at least one non-empty support group.")


@dataclass(frozen=True)
class EvidenceCoverage:
    status: str  # "evaluated" | "unanswerable" | "no_required_facts"
    evidence_recall: float | None
    complete_coverage: bool | None
    supported_fact_ids: tuple[str, ...]
    unsupported_fact_ids: tuple[str, ...]
    total_required_facts: int


def evaluate_evidence_coverage(
    retrieved_evidence: Iterable[EvidenceRef],
    required_facts: Sequence[RequiredFact],
    *,
    answerable: bool = True,
) -> EvidenceCoverage:
    retrieved = set(retrieved_evidence)  # duplicates cannot double-count
    fact_ids = [f.fact_id for f in required_facts]
    if len(fact_ids) != len(set(fact_ids)):
        raise ValueError("Required fact IDs must be unique.")
    if not answerable:
        return EvidenceCoverage("unanswerable", None, None, (), tuple(fact_ids), len(fact_ids))
    if not required_facts:
        return EvidenceCoverage("no_required_facts", None, None, (), (), 0)
    supported, unsupported = [], []
    for fact in required_facts:
        ok = any(all(ref in retrieved for ref in group) for group in fact.support_groups)
        (supported if ok else unsupported).append(fact.fact_id)
    return EvidenceCoverage(
        status="evaluated",
        evidence_recall=len(supported) / len(required_facts),
        complete_coverage=not unsupported,
        supported_fact_ids=tuple(supported),
        unsupported_fact_ids=tuple(unsupported),
        total_required_facts=len(required_facts),
    )


def retrieved_evidence_from_hits(hits) -> set[EvidenceRef]:
    """Collect (document_id, passage_id) refs from retrieval hits."""
    return {
        (hit.chunk.document_id, passage_id)
        for hit in hits
        for passage_id in hit.chunk.passage_ids
    }
