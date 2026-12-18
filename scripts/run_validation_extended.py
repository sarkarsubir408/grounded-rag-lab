from __future__ import annotations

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
from rag_portfolio.validation_run import run_synthetic_generalisation, run_validation_extended


def main() -> None:
    calibration = json.loads(
        (PROJECT_ROOT / "reports/public_release/abstention_calibration.json").read_text()
    )
    threshold = calibration["retrievers"]["bm25"]["threshold"]
    documents = load_documents_from_directory(PROJECT_ROOT / "data/corpus")
    payload = load_questions(PROJECT_ROOT / "data/evaluation/questions.json")
    validation = [q for q in payload["questions"] if q["split"] == "validation"]
    result = run_validation_extended(documents, validation, bm25_threshold=threshold)

    fixture = json.loads(
        (PROJECT_ROOT / "data/evaluation/generalisation_synthetic.json").read_text()
    )
    synth_docs = [
        SourceDocument(d["document_id"], d["name"],
                       tuple(TextSegment(s["passage_id"], s["text"]) for s in d["segments"]))
        for d in fixture["documents"]
    ]
    generalisation = run_synthetic_generalisation(
        synth_docs, fixture["questions"], bm25_threshold=threshold
    )
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"python": sys.version, "platform": platform.platform()},
        "blocker_dense_hybrid": "sentence-transformers/torch not installed in local venv; BM25-only run, no dense/hybrid numbers fabricated",
        "calibration_preserved": True, "held_out_used": False,
        "validation_extended": result, "synthetic_generalisation": generalisation,
    }
    out = PROJECT_ROOT / "reports/validation_extended_2026-12-18.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    for row in result["summary"]:
        print(row)
    print("Abstention BM25:", result["abstention_bm25"])
    print("Synthetic macro:", generalisation["answerable_macro"])
    print("Synthetic abstention:", generalisation.get("abstention_at_preserved_bm25_threshold"))


if __name__ == "__main__":
    main()
