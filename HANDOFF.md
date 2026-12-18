# HANDOFF

## 18 December 2026 — Recovery baseline + M2 (branch `feature/recovery-baseline-m2`)

- Baseline: `main` `ae5b45e`, **77 tests passed** before changes
  (Python 3.12.3 Linux; project target 3.11; sentence-transformers/torch not
  installed locally, embedding paths mocked/lazy in tests).
- Changes: multi-page PDF passage-ID uniqueness fix in
  `src/rag_portfolio/ingestion.py` (+3 tests in `tests/test_ingestion.py`),
  GitHub Actions CI (`.github/workflows/ci.yml`, Python 3.11, full
  requirements), `docs/reconciliation_2026-12-18.md`,
  `docs/investigation_register.md`, README note.
- After: **80 tests passed**. Ruff clean on changed files; 15 pre-existing
  findings elsewhere (16 before), not fixed here.
- Benchmarks, calibration artifacts, held-out data untouched; no held-out
  tuning. Bundled corpus IDs/fingerprint unchanged.
- Limitations: full local `requirements.txt` install not completed (disk
  error on torch); CI is authoritative full-dependency check. Workflow-file
  push may need extra GitHub App workflow permission.
- Next: owner review/merge decision, then M1 evidence-label rebuild with
  human validation (teach concepts first, one example at a time).
- Do not merge to `main` without owner approval.
- Push result 18 Dec 2026: branch pushed without `.github/workflows/ci.yml`;
  including it failed with GitHub 403 "Resource not accessible by
  integration" (workflow permission). Add the workflow file manually on
  GitHub or grant workflow permission, then CI will run.

## 18 December 2026 — M1/M3 evaluation layer (same branch)

- Added `src/rag_portfolio/evidence.py`: required-facts evidence-recall
  evaluation (no double counting, alternative + multi-passage support
  groups, unanswerable/no-required-facts handled separately with
  recall=None). Example fixture
  `data/evaluation/evidence_labels_draft.json` is DRAFT, pending owner
  human validation — NOT human-reviewed, no benchmark claims from it.
- Added context metrics to `src/rag_portfolio/metrics.py`:
  context precision/recall, redundancy (repeated evidence refs),
  whitespace context-token counts, latency measurement utility.
  Definitions are explicit in docstrings.
- Tests: 80 -> **88 passed** (+8). Validation-split live evaluation not
  run (embedding model not installed locally); metrics unit-tested,
  limitation recorded. Benchmarks/calibration/held-out untouched.
- CI workflow file remains local only (workflow permission missing);
  no push attempt for it in this increment.
- Next: owner human validation of evidence labels (one at a time),
  then validation-split extended-metric run; merge decision remains owner's.

## 18 December 2026 — M6/M7/M9 utilities (same branch)

- M6: `analyze_abstention` fixed-threshold error analysis (false accept/
  abstain counts+rates+case IDs, answer coverage, balanced accuracy).
  Synthetic/validation-labelled fixtures only; calibration artifacts and
  thresholds preserved, never recalibrated here.
- M7: `src/rag_portfolio/grounding.py` claim-level prototype —
  citation correctness/completeness and unsupported-claim detection via
  deterministic lexical overlap, explicitly labelled NOT semantic proof.
- M9: `profile_search_components` median encode/dense/BM25/rank timings.
  Both score components are required downstream (hit metadata, hybrid RRF,
  abstention dense signal), so no computation skipped; search-result
  equivalence before/after profiling is tested.
- Tests: 88 -> **95 passed** (+7 in `tests/test_m6_m7_m9.py`).
  Benchmarks/calibration/held-out untouched. CI workflow still local only.
- Next: owner label validation, validation-split runs, merge decision.
