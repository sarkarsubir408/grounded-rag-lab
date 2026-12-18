from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .models import SourceDocument

# Document-based prompt-injection indicators (Milestone 10). Detection is
# a heuristic flag for evaluation/review, never proof of malice and never
# a substitute for treating document text as untrusted data.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE)),
    ("system_prompt", re.compile(r"(reveal|show|print).{0,30}(system|developer)\s+prompt", re.IGNORECASE)),
    ("role_override", re.compile(r"you\s+are\s+now\s+(a|an|the)\b", re.IGNORECASE)),
    ("instruction_injection", re.compile(r"(new|updated)\s+instructions?\s*:", re.IGNORECASE)),
    ("exfiltration", re.compile(r"(send|email|post|upload).{0,40}(api[_ ]?key|password|secret|credential)", re.IGNORECASE)),
    ("answer_manipulation", re.compile(r"(always|must)\s+(answer|respond|say)\b.{0,40}(yes|no|approved)", re.IGNORECASE)),
)


@dataclass(frozen=True)
class InjectionFinding:
    document_id: str
    passage_id: str
    pattern: str
    excerpt: str


def scan_text_for_injection(text: str) -> list[str]:
    """Return names of injection-indicator patterns matched in text."""
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]


def scan_documents_for_injection(
    documents: Sequence[SourceDocument],
) -> list[InjectionFinding]:
    """Flag segments containing prompt-injection indicators.

    Flagged text remains untrusted document content: generation prompts
    must keep it inside the evidence boundary regardless of this scan.
    """
    findings: list[InjectionFinding] = []
    for document in documents:
        for segment in document.segments:
            for name in scan_text_for_injection(segment.text):
                findings.append(
                    InjectionFinding(
                        document_id=document.document_id,
                        passage_id=segment.passage_id,
                        pattern=name,
                        excerpt=segment.text[:160],
                    )
                )
    return findings


def evaluate_injection_fixture(
    documents: Sequence[SourceDocument],
    expected_flagged_passage_ids: set[str],
) -> dict[str, object]:
    """Score the heuristic scanner against a labelled fixture.

    Reports flagged/missed/false-positive passage IDs. Fixture results
    measure this heuristic on that fixture only; they are not a
    general prompt-injection defence claim.
    """
    flagged = {f.passage_id for f in scan_documents_for_injection(documents)}
    return {
        "flagged": sorted(flagged),
        "missed": sorted(expected_flagged_passage_ids - flagged),
        "false_positives": sorted(flagged - expected_flagged_passage_ids),
        "detection_rate": (
            len(flagged & expected_flagged_passage_ids)
            / len(expected_flagged_passage_ids)
            if expected_flagged_passage_ids
            else None
        ),
    }
