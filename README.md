# Grounded RAG Lab

Grounded RAG Lab is a small, inspectable RAG retrieval study and Streamlit prototype. This public-release version uses a six-document corpus, a reviewed 25-question evaluation set, and a separate retrieval-only benchmark. It supports the OpenAI Responses API and local Ollama generation with Qwen3 4B. Generation is disabled by default and requires explicit authorization for each request.

## Project status

- **Corpus:** six documents: one synthetic educational chunking guide and five technical notes. Their provenance is recorded in data/source_manifest.json.
- **Questions:** 25 project-owner-approved annotations. Validation contains 8 questions (6 answerable, 2 unanswerable); the held-out test split contains 17 (15 answerable, 2 unanswerable). Each of the 21 answerable questions has a valid corpus passage reference.
- **Retrieval:** Dense, BM25, and Hybrid using Reciprocal Rank Fusion (RRF), compared across 100/20, 150/20, 100/0, and 100/40 word chunk-size/overlap settings at K=3 and K=5.
- **Fresh experiment outputs:** 12 combinations, 408 per-query rows, and 24 macro-summary rows are stored under reports/public_release/. Unanswerable questions have empty evidence and are excluded from answerable-query macro averages.
- **Abstention:** the Streamlit app loads reports/public_release/abstention_calibration.json. Its thresholds were selected from C01–C08 only and are provisional; they are retrieval signals, not confidence probabilities.
- **Application:** TXT, Markdown, and text-based PDF ingestion, in-memory indexing, and dense/BM25/hybrid retrieval are implemented. The original stabilized Jupyter notebook is intentionally excluded: its saved outputs contain excerpts from the previous corpus and local runtime URLs. It remains in the original project; this public-release workspace contains no notebook or replacement notebook.

The results are specific to this small corpus and reviewed dataset. Six manual Streamlit smoke checks on November 16, 2026 covered retrieval-gate outcomes for C01 and C06 across Dense, BM25, and Hybrid. The November 30 local generation check is recorded separately below. See the [validation report](reports/public_release/validation_results.md).

## Setup (Python 3.11)

Windows (PowerShell):

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    Copy-Item .env.example .env

Linux / macOS:

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    cp .env.example .env

Python 3.11 is the validated target (`requires-python >=3.11,<3.12`).
Dependencies in `requirements.txt` are exact-pinned; there is no lockfile
with hashes yet, so a fresh install resolves transitive dependencies at
install time. Invalid configuration values (unknown provider, non-positive
timeout/RRF constant, malformed numbers/booleans, empty embedding or
calibration settings) fail fast with a `ConfigurationError` naming the
setting, instead of failing later inside a request.

The embedding model name and revision are pinned in .env.example. First use may download model weights. For offline execution after packages and model weights are cached, set HF_HUB_OFFLINE=1.

## Run the retrieval experiments

    python scripts/run_retrieval_only_experiments.py

This runs the 4 × 3 matrix using held-out questions T01–T17 and writes fresh CSVs and metadata under reports/public_release/. It does not calibrate thresholds, generate answers, or call an LLM. See the [retrieval experiments](docs/retrieval_experiments.md) for metric definitions and exact recorded results.

In the current saved run, 150/20 has the highest macro nDCG@5 for Dense (0.9509378748381727), BM25 (0.940233980057931), and Hybrid (0.9606722198167797). 100/40 has the highest Precision@5 for Dense (0.36000000000000004), BM25 (0.3466666666666667), and Hybrid (0.38666666666666666). These are descriptive results for this corpus and question set, not universal chunking recommendations. At K=5 there were no answerable retrieval misses; at K=3, Dense 100/20 missed T03 and the other 11 combinations had no answerable misses.

## Abstention calibration

The bundled calibration was freshly computed from validation questions C01–C08 only (6 answerable, 2 unanswerable), using the app's 100/20 chunking, K=5, and RRF constant 60. Its corpus fingerprint is:

    355cca24544ce738ec98687bc5480c67827a51fbd04b07185a227a1d24569c8c

| Method | Provisional threshold |
|---|---:|
| Dense | 0.5586917400360107 |
| BM25 | 9.107469618115733 |
| Hybrid | 0.5586917400360107 |

These values are method-specific retrieval signals, not probabilities. Eight validation questions are too few to establish reliable generalization. The app checks the artifact's corpus fingerprint, embedding configuration, chunking configuration, K, and RRF constant. If the configured artifact is missing or mismatched, the app reports an uncalibrated state, keeps retrieval available, and blocks answer generation; it does not silently fall back to the historical calibration file. See [calibration metadata](reports/public_release/calibration_metadata.json) and [validation results](reports/public_release/validation_results.md).

Git checks out `data/corpus/*.md` with LF line endings on every platform to preserve the bundled corpus fingerprint. On Windows, run `git ls-files --eol -- data/corpus` to check the working-tree line endings. If a checkout made before this rule still shows `w/crlf`, a fresh clone of the updated branch will write those files with LF.

## Run the application

    streamlit run streamlit_app.py

Choose the bundled corpus or upload TXT, Markdown, and text-based PDF documents, then build the in-memory index. Retrieval works without OpenAI credentials. For uploaded documents, answer generation remains blocked until a human-reviewed validation set for that corpus is calibrated.

### Enable generation

- **OpenAI Responses API.** Keep `RAG_GENERATION_PROVIDER=openai` (the default), set `OPENAI_MODEL` and `OPENAI_API_KEY` in your local `.env`, and set `RAG_ENABLE_LIVE_API=true`. OpenAI usage may be billed.
- **Local Ollama.** On the same machine and network namespace as the Python app, install Ollama, start `ollama serve` if the service is stopped, and run `ollama pull qwen3:4b`. Set `RAG_GENERATION_PROVIDER=ollama` and `RAG_ENABLE_LIVE_API=true` in your local `.env`. The app sends the question and retrieved passages only to `127.0.0.1:11434` for generation. Ollama needs no OpenAI credentials.

The Ollama adapter enables Qwen3 thinking and returns only the final text from `message.content`. A response must finish with `done=true` and `done_reason=stop`. Malformed responses and answers cut short by the output limit are withheld.

Start Streamlit, build the bundled corpus index, and select Hybrid. For a local smoke check, enter “Which measurement units can a fixed-size chunker use to decide how much text to place in a chunk?”, check the selected provider's authorization box, and submit. Look for an `answered` status and inspect the cited passages. Submit again with the box unchecked to verify that a new request needs fresh authorization. To validate from the command line, see the [one-answer review workflow](docs/human_review.md).

Keep `.env` out of version control.

## Tests and validation

    python -m pytest -q

The project owner recorded the following results on Windows 11 with Python 3.11.4 on November 30, 2026.

- **Automated tests.** 77 passed in 18.36 seconds. Generation tests used mocks.
- **Live local inference.** Ollama 0.40.19 with Qwen3 4B successfully generated a response through its local REST API.
- **Manual end-to-end RAG check.** An authorized submission generated the answer below. The retrieval signal was `0.6851`, above the abstention threshold of `0.5587`. The owner checked `[S1]` and confirmed that the cited passage supports the answer. Resubmitting without authorization returned `generation_disabled` while retrieval remained available.

> A fixed-size chunker can use words, characters, or tokens as measurement units [S1].

The manual check covers one answer and its citation. Hosted OpenAI API inference and comprehensive answer quality remain unverified.

The public-release validation record is in [reports/public_release/validation_results.md](reports/public_release/validation_results.md). Root-level reports outside `reports/public_release/` are local historical records, not active public-release workflows or current benchmark results, and are excluded from the recommended first-public-commit file list. `scripts/run_legacy_comparison.py`, `data/evaluation/legacy_ground_truth.json`, and `data/evaluation/legacy_historical_metrics.json` remain local archival material only; they depend on the removed baseline corpus or notebook and are excluded from the public-release file list.

## Project layout

    data/corpus/                    Six current corpus documents
    data/evaluation/questions.json  25 approved questions (8 validation, 17 test)
    notebooks/                       No notebook included; see exclusion note above
    src/rag_portfolio/              Ingestion, chunking, embeddings, retrieval, evaluation, and app logic
    scripts/run_retrieval_only_experiments.py  Current retrieval benchmark runner
    scripts/run_one_answer_review.py           Optional one-call answer review tool
    streamlit_app.py                 Interactive UI
    tests/                           Offline automated tests
    reports/public_release/          Current retrieval and calibration artifacts
    reports/                         Local historical records; exclude root-level files from public release
    docs/                            Architecture, provenance, experiments, and portfolio notes

## Recovery baseline and M2 (18 December 2026)

The later 146-test local checkpoint was lost; GitHub `main` (`ae5b45e`, 77
tests) is the surviving baseline. Branch `feature/recovery-baseline-m2`
confirms 77 tests before changes, 80 after M2, and 88 after the M1/M3 evaluation layer (evidence coverage + context metrics; draft labels pending owner human validation, not human-reviewed), 95 after M6/M7/M9 utilities (fixed-threshold abstention error analysis, lexical-baseline claim grounding — not semantic proof, retrieval component profiling), 107 after M4/M5/M10 (passage-range ownership with metadata-equivalence tests, opt-in sentence chunking with default unchanged, lexical reranker evaluation harness — not a cross-encoder, prompt-injection heuristic scanner and malformed-input tests), 122 after M8/M11/M12 (evaluation-framework decision record — custom evaluator retained, DeepEval pilot pending on Windows/Ollama host, RAGAS not integrated; opt-in index persistence with fingerprint validation and incremental add, default in-memory unchanged; configuration validation hardening and Linux setup docs), 126 after the live BM25-only validation-split extended-metrics run (synthetic generalisation fixture, not human-reviewed; preserved BM25 abstention threshold did not transfer to the fresh synthetic corpus), and 131 after the dense/hybrid validation run via optional fastembed ONNX MiniLM (same model family, revision not pinned; 100/20 K=5 dense/hybrid recall 1.0 on validation) plus per-collection abstention recalibration experiment A on a synthetic disjoint calibration/held-out fixture (recalibrated threshold recovered skipped answerable questions with no unsupported answers; not human-reviewed, not a benchmark), adds GitHub Actions CI
(Python 3.11), a final audit (ruff clean in `src/` and `tests/`; four
intentional findings remain in scripts/app, documented in HANDOFF), a
[study guide](docs/study_guide.md) and [interview Q&A](docs/interview_qa.md)
based only on implemented work, and fixes duplicate auto passage IDs across PDF pages
(explicit IDs preserved; duplicate explicit IDs now rejected). See
[reconciliation](docs/reconciliation_2026-12-18.md),
[investigation register](docs/investigation_register.md), and
[HANDOFF.md](HANDOFF.md). Benchmarks and abstention calibration are unchanged.

## Licensing and provenance

The MIT license applies only to the software files listed in [LICENSE](LICENSE). It does not license the corpus, documentation, reports, or other learning materials; see [CONTENT_NOTICE.md](CONTENT_NOTICE.md).

data/corpus/chunking_guide.md is synthetic educational content created with ChatGPT assistance. The exact generation prompt and an external source URL were not recorded, and its exact external provenance has not been independently established. No exclusive-ownership or copyright-uniqueness claim is made. The five other technical corpus documents are project-authored summaries with source information recorded in data/source_manifest.json; third-party source materials retain their own rights and licenses.
