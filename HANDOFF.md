# HANDOFF

## Research follow-up from PR #2 audit

`feature/grounding-reliability-research` builds on `7535794` and is
separate from PR #2. 199 local passes, Ruff clean. The PR itself passed
194 on [push](https://github.com/sarkarsubir408/grounded-rag-lab/actions/runs/50438246189)
and [pull request](https://github.com/sarkarsubir408/grounded-rag-lab/actions/runs/50438252623).
Check merge status on GitHub before basing further work on main.

- [Offline measurements](docs/offline_research.md) found five false
  accepts each for lexical and MiniLM claim checks on 12 synthetic drafts.
  No adoption. At 10k hashing chunks a full warm hit was 1.61× faster.
  Keep local caching optional and trusted. Review any old upload caches.
- [Independent collection design](docs/independent_collection.md) awaits
  owner review. M1 examples use placeholders and require real span labels.
  [Windows pilot](docs/windows_pilot.md) has verified archive hashes and
  a mock-only caller diagnostic. Blocked process attempts remain unexplained.
  No live scores or 24-case authorisation.
- ARCH-01 remains open. Four historical M3 originals are unavailable.
  No reconstruction, held-out tuning, reserve use or production changes.

## PR #2 audit from a68b110

Python 3.11 baseline 185 passed. After fixes 194 passed with Ruff clean.
Both CPU torch and the remaining 80 pins installed with hashes in a fresh
environment. Uploads bypass cache. Bundled cache keys cover provenance.
Measurement scripts preserve historical reports and write to reports/local.
Validation replay with FastEmbed 0.10.0 matched all 144 query rows, 96
summary rows and 12 headroom groups within 1e-12. No decision changed.
Review the draft labels with the owner before evidence-based tuning.

## 18 December 2026 — Persistence wiring + hash lockfile (PR #2 branch)

Engineering hygiene on `feature/headroom-chunking-measurement`; defaults,
calibration, benchmarks, held-out untouched. Tests 179 -> 185 passed,
ruff clean.

- M11 wired opt-in: `src/rag_portfolio/index_cache.py` +
  `RAG_INDEX_CACHE_DIR` in app/config. Unset = in-memory build, no disk.
  Cache hit requires exact chunk-set + model/revision match; corrupt or
  mismatched entries rebuild (`rebuilt-after-cache-miss`), never trusted.
- Load-vs-rebuild measured (`scripts/run_persistence_benchmark.py`,
  `reports/persistence_load_vs_rebuild_2026-12-18.json`,
  `docs/persistence_and_lockfile_2026-12-18.md`): synthetic 100/1,000/
  5,000 chunks, load 5.46/58.69/316.68 ms vs rebuild 16.68/180.53/
  854.62 ms (2.7-3.1x). Hashing encoder used — fastembed model download
  timed out here — no general speedup bound; rerun `--fastembed`
  where model available. Decision: keep opt-in, default in-memory.
- Original 84-pin file included GPU packages. Superseded by the hash-verified
  CPU install above.
- Next: M1 human evidence-label validation with owner.

## 18 December 2026 — Headroom + chunking measurement (branch `feature/headroom-chunking-measurement`)

From `main` `64d84de` (171 tests, PR #1 merged, CI green). Validation
split only; held-out, defaults, calibration untouched. New
`src/rag_portfolio/headroom.py` (oracle pool ceiling/headroom +
strategy comparison), `scripts/run_headroom_chunking.py`,
`reports/headroom_chunking_2026-12-18.json`,
`docs/headroom_chunking_2026-12-18.md`, +8 tests.

- M5 decision: at production 100/20 dense/hybrid recall@5 = 1.000,
  oracle pool-10/20 recall headroom = 0.000 (BM25 +0.083 from C05
  ranks 5/6). Lexical reranker hurts (recall@5 → 0.750). Cross-encoder
  NOT justified now; re-measure on larger human-reviewed collection.
  Corpus is tiny (27 chunks at 100/20; pool-20 = 74% of corpus).
- M4a decision: sentence chunking mean recall@5 0.972 vs fixed-word
  0.921 over 12 cells (wins 7, ties 3, loses 2), but both losses are
  production 100/20 dense/hybrid (1.000 → 0.917). Keep opt-in, do NOT
  adopt as default; adoption would need M1 labels + recalibration.
- Next: M1 human evidence-label validation with owner.

## PR #1 audit after the recovery increments

Audited `babd5fc94d1878037e10195ed6403de3b3b48cc0` in a fresh Linux Python
3.11.18 environment with all requirements and CPU PyTorch. The full suite
passed 131 tests in 6.05 s and 171 in 3.69 s after fixes.
Earlier sections below are historical snapshots, including CI limitations.
Check [Actions](https://github.com/sarkarsubir408/grounded-rag-lab/actions)
for remote runs. The lost 146-test checkpoint remains separate.

Both fastembed 0.10.0 (ONNX export `d13954661f83248295ba75c1ed411eef3b7b936e`
at audit time) and sentence-transformers 6.3.0 (pinned revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) reproduced all 256 archived
ordered validation rows across 4 chunk settings, 2 methods, 8 questions and
4 K values. The runtimes can still differ. With the pinned encoder C03 scored
0.5586917996 against 0.5586917400, close enough that numerical variation matters.

| Validation, 100/20 K=5 | Recall | MRR | nDCG |
|---|---:|---:|---:|
| Dense | 1.000 | 1.000 | 0.987 |
| Hybrid | 1.000 | 0.917 | 0.921 |
| BM25 | 0.917 | 0.867 | 0.835 |

These are chunk-level macro averages over six answerable validation questions.
The eight validation questions also supplied the original thresholds. The
synthetic experiment replay matched the saved object exactly. Calibration on
RC01–12 yielded 5.013994 against 9.107470 transferred. Of 12 RH cases, no
cutoff admitted 12 (4 unanswerable), transfer admitted 4 (0 unanswerable)
and recalibration admitted 8 (0 unanswerable). No answers were generated.
IDs and normalized texts are disjoint within each split pair. Semantic
independence is unproven. Data, reports and production thresholds are unchanged.

CLI and Streamlit share calibration validation. Older calibration without a
strategy applies only to fixed-word chunks. See the investigation register
for other fixes. Synthetic ownership list sizes reproduced at 80,560 and
1,200 bytes, excluding referenced objects and working memory.
Generation tests use mocks. Draft evidence examples await human validation.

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

## 18 December 2026 — M4/M5/M10 utilities (same branch)

- M4b: per-word passage ownership replaced by `OwnershipRange` spans in
  `chunking.py`; chunk text/passage/page metadata equivalence vs the old
  per-word reference is parametrized-tested, so the optimisation is
  adopted. Synthetic measurement (10 docs, 10,000 words, this machine):
  50 ranges / 1,200 shallow bytes vs 10,000 per-word entries / 80,560
  shallow bytes; build time similar (~0.43 vs ~0.41 ms mean). Shallow
  getsizeof understates per-word cost; timing is environment-dependent.
- M4a: boundary-aware sentence chunking behind
  `strategy="sentence"` / `RAG_CHUNKING_STRATEGY=sentence`; default
  `fixed_word` unchanged, invalid strategy rejected. Sentence splitter
  is simple punctuation-based (abbreviations may split early); long
  sentences fall back to fixed-word splitting. No retrieval-benefit
  claim yet; default change would need validation measurement +
  abstention recalibration.
- M5: `reranking.py` evaluation harness — candidate-pool recall ceiling,
  before/after metrics, candidate-pool failures separated from
  reranking failures. Deterministic lexical-overlap reranker baseline,
  explicitly NOT a cross-encoder; default retrieval unchanged.
- M10: `robustness.py` heuristic prompt-injection scanner + labelled
  fixture evaluation (flag for review only, not a defence claim;
  document text stays untrusted), malformed-input tests (unsupported
  type, empty, invalid UTF-8, corrupt PDF, whitespace-only).
- Tests: 95 -> **107 passed** (+12 in `tests/test_m4_m5_m10.py`).
  Ruff clean on new/changed files except one pre-existing config.py
  finding left alone. Benchmarks/calibration/held-out untouched.
  CI workflow still local only (workflow permission missing).
- Next: owner label validation, validation-split runs (candidate recall,
  sentence-chunking benefit), merge decision remains owner's.

## 18 December 2026 — M8/M11/M12 (same branch)

- M8: `docs/evaluation_framework_comparison.md` decision record from
  surviving pilot evidence — retain custom evaluator, DeepEval pilot
  pending live run on Windows/Ollama host (mock checks only, no Qwen3
  scores claimed), RAGAS not integrated. Decision matrix included.
- M11: opt-in `src/rag_portfolio/persistence.py` — save/load embeddings
  + chunk metadata (`manifest.json` + `embeddings.npy`, no pickle),
  fingerprint + embedding model/revision validation on load (tamper and
  model mismatch rejected), incremental `add_records` encoding only new
  chunks (BM25 rebuilt deterministically). Default in-memory app
  behaviour unchanged; not wired into Streamlit. No vector DB/ANN —
  unjustified at current scale; load-vs-rebuild benefit unmeasured.
- M12: config validation hardening (unknown provider, non-positive/
  non-finite timeout, non-positive RRF constant, malformed numeric/
  boolean env values, empty embedding/calibration settings fail fast
  with named `ConfigurationError`); README Linux + Windows setup;
  architecture doc updated; dependency review: exact pins in
  `requirements.txt`, no hash lockfile yet (transitives resolve at
  install time) — recorded as limitation.
- Tests: 107 -> **122 passed** (+15 in `tests/test_m8_m11_m12.py`).
  Ruff clean on new files; one pre-existing config.py finding left.
  Benchmarks/calibration/held-out untouched. CI workflow still local
  only (workflow permission missing).
- Next: owner label validation, DeepEval pilot rerun on Windows host,
  validation-split runs, merge decision remains owner's.

## 18 December 2026 — Live validation extended run (same branch)

- BM25-only live run on validation split C01-C08 (dense/hybrid NOT run:
  sentence-transformers/torch not installed in local venv; no fabricated
  numbers). K=1/3/5/10 x 4 chunk configs: precision/recall/hit/MRR/nDCG,
  context precision/recall, redundancy, context tokens, latency (incl.
  BM25 index rebuild). 100/20 K=5: recall 0.917, MRR 0.867, redundancy
  0.141, 466.5 tokens, ~1.81 ms. 150/20 reaches recall 1.0 at K=3 on
  these 6 answerable questions — observation only, no config change.
- Abstention at preserved BM25 threshold 9.107 (in-sample, same 8 Qs):
  false-accept C06, false-abstain 0, balanced accuracy 0.75.
- Fresh synthetic generalisation fixture (4 diverse fictional docs, 10
  synthetic labelled Qs, NOT human-reviewed): BM25 recall@5 1.0, MRR
  0.929; preserved threshold transfer failed (0/10 answered, 7 false
  abstains) — BM25 score scale is corpus-dependent, per-collection
  recalibration required. No recalibration/tuning performed.
- Report: docs/validation_extended_2026-12-18.md +
  reports/validation_extended_2026-12-18.json;
  scripts/run_validation_extended.py reproduces.
- Tests: 122 -> 126 passed (+4). Calibration/held-out untouched.
  CI workflow still local only.
- Next: dense/hybrid validation run with embeddings, owner label
  validation, merge decision remains owner's.

## 18 December 2026 — Dense/hybrid validation + recalibration experiment A

- Dense/hybrid blocker resolved without torch: optional fastembed==0.10.0
  ONNX export of all-MiniLM-L6-v2 (Qdrant/all-MiniLM-L6-v2-onnx, 384-dim).
  Same model family/dimension as pinned sentence-transformers model but
  NOT pinned revision/runtime; labelled as such, core pins unchanged.
  C03 dense signal 0.558692 vs preserved threshold 0.55869174 (close).
- Validation C01-C08 only, K=1/3/5/10 x 4 configs x dense/hybrid.
  100/20 K=5: dense recall 1.0 MRR 1.0 nDCG 0.987 redundancy 0.223
  475.5 tokens ~5.2 ms; hybrid recall 1.0 MRR 0.917 nDCG 0.921.
  Abstention at preserved thresholds in-sample: dense+hybrid answered
  6/8, false-accept/abstain 0, balanced accuracy 1.0. No config change.
- Experiment A (recalibration.py): synthetic fixture 8 docs/24 Qs,
  calibration RC01-12 / held-out RH01-12 disjoint, NOT human-reviewed.
  Recalibrated BM25 threshold 5.014 (calibration only) vs original 9.107.
  Held-out: no cutoff answer 1.0 unsupported-of-answered 0.333 skipped 0;
  original answer 0.333 unsupported 0 skipped-answerable 0.5;
  recalibrated answer 0.667 unsupported 0 skipped 0. Method smoke test,
  not benchmark; human-reviewed collection still needed.
- Report docs/dense_hybrid_recalibration_2026-12-18.md +
  reports/dense_hybrid_recalibration_2026-12-18.json;
  scripts/run_dense_hybrid_recalibration.py reproduces.
- Tests: 126 -> 131 passed (+5). Calibration/held-out test untouched.
  CI workflow still local only.
- Next: owner label validation, human-reviewed independent collection,
  merge decision remains owner's.

## 18 December 2026 — Final polish: study guide, interview Q&A, audit

- Added `docs/study_guide.md` (what/why/how/example per milestone, simple
  language, honest limits) and `docs/interview_qa.md` (12 Q&A + numbers,
  based only on implemented work on this branch).
- Final audit: **131 tests passed** (unchanged count). Ruff: fixed all
  findings in `src/` and `tests/` (import modernisation, set comprehension,
  ClassVar annotation — behaviour-preserving, suite green after) plus
  autofixes in scripts/app. Four intentional findings remain:
  TRY004 x2 in `scripts/run_retrieval_only_experiments.py` (ValueError for
  malformed dataset content is deliberate) and BLE001 x2 in
  `streamlit_app.py` (UI boundary must surface any indexing/request error
  to the user instead of crashing).
- README accuracy: recovery-baseline paragraph extended with audit +
  study/interview docs; historical 77-test Windows record kept as-is
  (dated owner record, not current count). Register M12 row updated.
- Limitations unchanged: CI workflow file local only (workflow
  permission), draft evidence labels pending owner human validation,
  synthetic fixtures not human-reviewed, dense run via ONNX MiniLM not
  pinned revision, no hash lockfile.
- Next: owner studies docs, validates evidence labels, merge decision
  remains owner's. Do not merge without owner approval.
