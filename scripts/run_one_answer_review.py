from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_portfolio.calibration import load_calibration_thresholds
from rag_portfolio.chunking import create_chunk_records
from rag_portfolio.config import ConfigurationError, LiveCallsDisabledError, Settings
from rag_portfolio.embeddings import load_embedding_model
from rag_portfolio.evaluation import load_questions
from rag_portfolio.generation import create_generation_provider
from rag_portfolio.ingestion import documents_fingerprint, load_documents_from_directory
from rag_portfolio.pipeline import answer_question
from rag_portfolio.retrieval import build_index


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate one answer for human review. OpenAI usage can incur an API charge."
    )
    parser.add_argument("--question-id", required=True, help="One held-out test question ID, such as T01.")
    authorization = parser.add_mutually_exclusive_group()
    authorization.add_argument(
        "--authorize-billable-call",
        action="store_true",
        help="Authorize one OpenAI API request. RAG_ENABLE_LIVE_API must also be enabled.",
    )
    authorization.add_argument(
        "--authorize-local-call",
        action="store_true",
        help="Authorize one local Ollama request. RAG_ENABLE_LIVE_API must also be enabled.",
    )
    args = parser.parse_args()

    settings = Settings.from_environment()
    if settings.generation_provider == "openai" and not args.authorize_billable_call:
        parser.error("No API request was sent. Pass --authorize-billable-call to authorize one billable request.")
    if settings.generation_provider == "ollama" and not args.authorize_local_call:
        parser.error("No API request was sent. Pass --authorize-local-call to authorize one local Ollama request.")
    try:
        settings.validate_generation_authorization(user_authorized_this_call=True)
    except (ConfigurationError, LiveCallsDisabledError) as error:
        parser.error(str(error))

    questions_payload = load_questions(PROJECT_ROOT / "data" / "evaluation" / "questions.json")
    question = next(
        (item for item in questions_payload["questions"] if item["id"] == args.question_id), None
    )
    if question is None or question["split"] != "test":
        parser.error("question-id must identify one question in the held-out test split.")

    documents = load_documents_from_directory(PROJECT_ROOT / "data" / "corpus")
    thresholds, status = load_calibration_thresholds(
        PROJECT_ROOT / settings.calibration_file,
        corpus_fingerprint=documents_fingerprint(documents),
        embedding_model=settings.embedding_model_name,
        embedding_revision=settings.embedding_model_revision,
        rrf_constant=settings.rrf_constant,
        chunking_strategy=settings.chunking_strategy,
    )
    provider = None
    if thresholds:
        try:
            provider = create_generation_provider(settings, user_authorized_this_call=True)
        except (ConfigurationError, LiveCallsDisabledError) as error:
            parser.error(str(error))
    else:
        print(f"Generation blocked: {status}", file=sys.stderr)
    model = load_embedding_model(settings.embedding_model_name, settings.embedding_model_revision)
    records = create_chunk_records(documents, chunk_size=100, overlap=20, strategy=settings.chunking_strategy)
    index = build_index(records, model)
    result = answer_question(
        question["question"], index, model, method="hybrid", thresholds=thresholds,
        provider=provider, top_k=5, rrf_constant=settings.rrf_constant,
    )
    record = {
        "question_id": question["id"],
        "question": question["question"],
        "reference_answer": question["reference_answer"],
        "gold_evidence": question["evidence"],
        "annotation_status": question["review_status"],
        "model_name": provider.model if provider else None,
        "answer_result": result.as_dict(),
        "review": {
            "correctness_rating_1_to_5": None,
            "contextual_relevance_rating_1_to_5": None,
            "faithfulness_rating_1_to_5": None,
            "reviewer": None,
            "review_date": None,
            "notes": None,
        },
    }
    output_path = PROJECT_ROOT / "reports" / "answer_review_records.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
    print(f"Review record appended to {output_path}.")


if __name__ == "__main__":
    main()
