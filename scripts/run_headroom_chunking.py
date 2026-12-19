from __future__ import annotations

"""Candidate-pool headroom + sentence-chunking measurement (M4a/M5).

Validation split only (C01-C08); held-out test split is never used.
Dense/hybrid use the optional fastembed ONNX MiniLM encoder
(pip install fastembed==0.10.0, no torch); revision not pinned, so
results are labelled with that runtime. No default, calibration, or
held-out change is made or implied by this measurement.
"""

import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_portfolio.evaluation import load_questions
from rag_portfolio.headroom import run_headroom_and_chunking
from rag_portfolio.ingestion import load_documents_from_directory
from rag_portfolio.validation_run import FastEmbedEncoder


def main() -> None:
    documents = load_documents_from_directory(PROJECT_ROOT / "data/corpus")
    payload = load_questions(PROJECT_ROOT / "data/evaluation/questions.json")
    validation = [q for q in payload["questions"] if q["split"] == "validation"]
    encoder = FastEmbedEncoder()
    result = run_headroom_and_chunking(documents, validation, encoder)
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "encoder_model": encoder.model_name,
            "encoder_runtime": encoder.runtime,
            "fastembed_install": "pip install fastembed==0.10.0 (optional, no torch)",
        },
        "calibration_preserved": True,
        "held_out_test_used": False,
        **result,
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    out = PROJECT_ROOT / "reports" / "local" / f"headroom_chunking_{stamp}.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(f"Wrote {out}")
    for key, entry in result["headroom_fixed_word"].items():
        s = entry["summary"]
        print(
            key,
            f"chunks={entry['chunk_count']}",
            f"recall@5={s['recall@5']:.3f}",
            f"pool10_ceiling={s['pool10_recall_ceiling']:.3f}",
            f"pool20_ceiling={s['pool20_recall_ceiling']:.3f}",
            f"oracle_recall@5_pool20={s['pool20_oracle_recall@5']:.3f}",
            f"headroom={s['pool20_recall_headroom@5']:.3f}",
        )
    for row in result["chunking_comparison"]:
        if row["top_k"] == 5:
            print(
                row["strategy"],
                row["configuration"],
                row["method"],
                f"chunks={row['chunk_count']}",
                f"recall@5={row['recall@5']:.3f}",
                f"mrr@5={row['mrr@5']:.3f}",
                f"ndcg@5={row['ndcg@5']:.3f}",
                f"redundancy@5={row['redundancy@5']:.3f}",
                f"tokens@5={row['context_tokens@5']:.1f}",
            )


if __name__ == "__main__":
    main()
