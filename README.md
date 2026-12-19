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
Dependencies in `requirements.txt` are exact-pinned, and
Linux x86_64 Python 3.11 CI verifies a separate CPU PyTorch wheel and
80 hashed pins including Ruff. Follow the [two-step locked install](docs/persistence_and_lockfile_2026-12-18.md#hash-lockfile-m12)
in a clean environment. Invalid configuration values (unknown provider, non-positive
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

Choose the bundled corpus or upload TXT, Markdown, and text-based PDF documents, then build the index (in-memory by default; bundled corpus only, opt-in disk cache in a private directory via `RAG_INDEX_CACHE_DIR`). Retrieval works without OpenAI credentials. For uploaded documents, answer generation remains blocked until a human-reviewed validation set for that corpus is calibrated.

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

See the [public-release record](reports/public_release/validation_results.md).
The dated JSON files directly under `reports/` contain separate validation and synthetic experiments.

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

## Recovery and PR audit

This branch rebuilds work from `ae5b45e`. The original 146-test checkout remains missing.
On Python 3.11, the audit reproduced 131 passes at `babd5fc` and 171 after PR #1 fixes.
PR #2 grew from 185 to 194 passing tests. This research branch passed 199.
See [HANDOFF](HANDOFF.md) for measured results, [investigations](docs/investigation_register.md)
for remaining work and [Actions](https://github.com/sarkarsubir408/grounded-rag-lab/actions) for CI.

- The CLI and app share calibration checks. Hybrid K=5, 100/20 fixed-word chunks and
  the shipped thresholds remain the defaults. `RAG_CHUNKING_STRATEGY=sentence` requires
  matching calibration for generation. The lexical reranker is an evaluation utility.
- Explicit passage IDs are reserved across the document. Duplicate markers are rejected.
  References to previously ambiguous PDFs require review and recalibration.
- Required-fact examples are drafts awaiting human review. The [research comparison](docs/offline_research.md)
  tests lexical overlap and MiniLM on synthetic drafts. The production validator checks source IDs only.
- The optional local index uses an unsigned checksum. Load trusted files only.
  The [Windows pilot](docs/windows_pilot.md) is still blocked before live scoring.

See the [study guide](docs/study_guide.md) and [interview Q&A](docs/interview_qa.md).

## Licensing and provenance

The MIT license applies only to the software files listed in [LICENSE](LICENSE). It does not license the corpus, documentation, reports, or other learning materials; see [CONTENT_NOTICE.md](CONTENT_NOTICE.md).

data/corpus/chunking_guide.md is synthetic educational content created with ChatGPT assistance. The exact generation prompt and an external source URL were not recorded, and its exact external provenance has not been independently established. No exclusive-ownership or copyright-uniqueness claim is made. The five other technical corpus documents are project-authored summaries with source information recorded in data/source_manifest.json; third-party source materials retain their own rights and licenses.
