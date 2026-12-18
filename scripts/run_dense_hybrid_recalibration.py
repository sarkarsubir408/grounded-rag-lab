from __future__ import annotations

"""Dense/hybrid validation run + abstention recalibration experiment A.

Requires optional lightweight ONNX encoder: pip install fastembed==0.10.0
(no torch). Model: sentence-transformers/all-MiniLM-L6-v2 ONNX export via
fastembed (Qdrant/all-MiniLM-L6-v2-onnx); revision not pinned, so results
are labelled with that runtime and not claimed identical to the pinned
sentence-transformers revision. Validation split only; held-out test
split is never used. Recalibration fixture is synthetic, not
human-reviewed; its held-out split is never used for calibration.
"""

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_portfolio.evaluation import load_questions
from rag_portfolio.ingestion import load_documents_from_directory
from rag_portfolio.models import SourceDocument, TextSegment
from rag_portfolio.recalibration import run_recalibration_experiment
from rag_portfolio.validation_run import FastEmbedEncoder, run_dense_hybrid_validation


def main() -> None:
    calibration = json.loads(
        (PROJECT_ROOT / "reports/public_release/abstention_calibration.json").read_text()
    )
    thresholds = {m: calibration["retrievers"][m]["threshold"] for m in ("dense", "hybrid")}
    documents = load_documents_from_directory(PROJECT_ROOT / "data/corpus")
    payload = load_questions(PROJECT_ROOT / "data/evaluation/questions.json")
    validation = [q for q in payload["questions"] if q["split"] == "validation"]

    encoder = FastEmbedEncoder()
    dense_hybrid = run_dense_hybrid_validation(
        documents, validation, encoder, thresholds=thresholds
    )

    fixture = json.loads(
        (PROJECT_ROOT / "data/evaluation/abstention_recalibration_synthetic.json").read_text()
    )
    synth_docs = [
        SourceDocument(d["document_id"], d["name"],
                       tuple(TextSegment(s["passage_id"], s["text"]) for s in d["segments"]))
        for d in fixture["documents"]
    ]
    recalibration = run_recalibration_experiment(
        synth_docs,
        [q for q in fixture["questions"] if q["split"] == "calibration"],
        [q for q in fixture["questions"] if q["split"] == "held_out"],
        original_threshold=calibration["retrievers"]["bm25"]["threshold"],
    )
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "encoder_model": encoder.model_name, "encoder_runtime": encoder.runtime,
            "fastembed_install": "pip install fastembed==0.10.0 (optional, no torch)",
        },
        "calibration_preserved": True, "held_out_test_used": False,
        "dense_hybrid_validation": dense_hybrid,
        "recalibration_experiment_a": recalibration,
    }
    out = PROJECT_ROOT / "reports/dense_hybrid_recalibration_2026-12-18.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    for row in dense_hybrid["summary"]:
        if row["top_k"] in (3, 5):
            print(row)
    print("Abstention:", json.dumps(dense_hybrid["abstention"], indent=2))
    print("Recalibrated threshold:", recalibration["recalibrated_threshold"])
    for name, policy in recalibration["held_out_policies"].items():
        print(name, {k: policy[k] for k in (
            "answered", "answer_rate", "unsupported_count",
            "unsupported_rate_of_answered", "unsupported_rate_of_unanswerable",
            "skipped_answerable_count", "skipped_answerable_rate")})


if __name__ == "__main__":
    main()
