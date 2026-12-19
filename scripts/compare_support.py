"""Offline research only. Each draft case supplies one claim and all its cited texts."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_portfolio.embeddings import (
    MODEL_NAME,
    MODEL_REVISION,
    encode_texts,
    load_embedding_model,
)
from rag_portfolio.grounding import lexical_overlap

CUTOFF = 0.50


def score_links(claim, sources, encoder):
    """Use cited texts only. No access to reference labels or uncited context."""
    if not claim.strip() or not sources or not all(text.strip() for text in sources.values()):
        raise ValueError("The pilot requires one nonempty claim with cited passages.")
    vectors = encode_texts(encoder, [claim, *sources.values()]).astype(np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise ValueError("Undefined cosine similarity for a zero vector.")
    unit = vectors / norms[:, None]
    return {
        "lexical": {k: lexical_overlap(claim, text) for k, text in sources.items()},
        "minilm": dict(zip(sources, (unit[1:] @ unit[0]).tolist(), strict=True)),
    }


def counts(pairs):
    return {
        "total": len(pairs),
        "agreement": sum(expected == seen for expected, seen in pairs),
        "false_accept": sum(seen and not expected for expected, seen in pairs),
        "false_reject": sum(expected and not seen for expected, seen in pairs),
        "positive_labels": sum(expected for expected, _ in pairs),
    }


def compare(cases, encoder):
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Expected unique draft cases.")
    scores = [score_links(c["claim"], c["sources"], encoder) for c in cases]
    results = {}
    for method in ("lexical", "minilm"):
        claims, links, rows = [], [], []
        for case, score in zip(cases, scores, strict=True):
            predicted = [k for k, v in score[method].items() if v >= CUTOFF]
            contributors = case["draft_contributors"]
            if not set(contributors) <= case["sources"].keys():
                raise ValueError("Draft link outside cited sources.")
            if case["draft_support"] not in {"full", "partial", "contradicted", "unsupported"}:
                raise ValueError("Invalid draft support category.")
            claims.append((case["draft_support"] == "full", bool(predicted)))
            links.extend((k in contributors, k in predicted) for k in case["sources"])
            rows.append({"id": case["id"], "scores": score[method], "accepted_links": predicted})
        results[method] = {"claims": counts(claims), "links": counts(links), "rows": rows}
    return results


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    cases = json.loads((ROOT / "experiments/support_draft.json").read_text(encoding="utf-8"))
    print(json.dumps({
        "status": "synthetic draft only, no human review",
        "model": MODEL_NAME, "revision": MODEL_REVISION, "cutoff": CUTOFF,
        "methods": compare(cases, load_embedding_model()),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
