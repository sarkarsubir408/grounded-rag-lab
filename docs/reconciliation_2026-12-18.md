# Recovery reconciliation — 18 December 2026

## Context

The later local checkpoint (146 passing tests, work through Milestone 7 and a
Milestone 8 DeepEval pilot) was lost and could not be found on the owner's PC,
Google Drive, or GitHub. The surviving authoritative code is GitHub `main` at
`ae5b45e` (77 tests). The Master Engineering Improvement Prompt V1.0
(14 December 2026) therefore understates later progress, while the surviving
baseline is behind the prompt. Prompt statuses are treated as history, not
current state. Surviving clues of later work: the DeepEval pilot bundle,
frozen evaluation protocol, six Milestone-7 cases, and the recorded decision
to retain the custom evaluator pending pilot results. Live pilot scoring never
ran.

## Verified baseline (this branch)

- Branch `feature/recovery-baseline-m2` from `ae5b45e`.
- Baseline confirmed before changes: **77 passed** (Python 3.12.3 on Linux;
  project target is Python 3.11 — see Limitations).
- After M2: **80 passed** (3 new ingestion tests).
- Ruff: changed files clean; 15 pre-existing findings elsewhere (16 before
  this branch). Unrelated findings were not fixed in this change.
- Benchmarks, abstention calibration artifacts, and held-out data untouched.
  No tuning against the held-out set.

## Historical milestone status at the initial M2 increment

For subsequent changes, see the [register](investigation_register.md)
and the [audit handoff](../HANDOFF.md). The CI file was absent at `babd5fc`.

| # | Milestone | Status |
|---|-----------|--------|
| 1 | Evidence labels / ground truth | Partial (older 25-question form); required-facts layer lost, rebuild with human validation |
| 2 | Provenance / ingestion | **Duplicate passage-ID bug fixed in this branch** (see below) |
| 3 | Top-K optimisation | Partial (K=3/5); no evidence-recall/context metrics |
| 4 | Chunking / memory | Partial; fixed-word only, per-word ownership remains |
| 5 | Reranker | Not implemented |
| 6 | Abstention | Partial; provisional thresholds, small calibration set |
| 7 | Semantic grounding | Not in surviving code; citation-ID existence only |
| 8 | RAGAS / DeepEval | Investigated; pilot harness survives, live scoring never ran |
| 9 | Efficiency / embedding compat | Partial; no latency profiling |
| 10 | Generalisation / robustness / security | Partial; no fresh-collection suite |
| 11 | Scalability / persistence | Not implemented; correctly deferred for 6-doc corpus |
| 12 | Engineering / portfolio | Partial; CI added in this branch, README partly stale |

Note: prompt milestone numbering differs from the later roadmap numbering
(M8 evaluation frameworks, M9 efficiency/persistence, M10 robustness,
M11 final review). Use `docs/investigation_register.md` as the single tracker
to avoid duplicate investigations.

## M2 fix in this branch

Bug (confirmed by failing tests first): `_segments()` was called per PDF
page and auto passage IDs used `len(segments) + 1`, restarting at
`<doc>:p0001` on every page, so multi-page PDFs produced duplicate passage
IDs and ambiguous evidence traceability. Auto IDs could also collide with
explicit marker IDs, and duplicate explicit IDs were silently accepted.

Fix: the used-ID set and auto counter are shared across pages; explicit IDs
are preserved verbatim, repeated explicit IDs raise `DocumentIngestionError`,
and auto IDs skip forward past explicit collisions. Compatibility: text and
single-page documents keep historical numbering; bundled corpus IDs and its
fingerprint are unchanged (existing corpus test passes). Multi-page PDF
passage IDs after page 1 change (they were previously ambiguous duplicates),
so fingerprints of multi-page PDFs will differ from the buggy version — this
is intentional and safer for calibration compatibility checks.

## Limitations

- Tests were run on Python 3.12.3, not the validated 3.11 target, and
  without `sentence-transformers`/torch installed (embedding paths are
  mocked/lazy in tests). CI pins Python 3.11 and full `requirements.txt`.
- Full `requirements.txt` install was not completed locally (disk error
  during torch download); CI is the authoritative full-dependency check.
- GitHub Actions workflow file is included locally; pushing workflow files
  may require additional GitHub App workflow permission (see PR notes).
