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
