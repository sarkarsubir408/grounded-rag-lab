# Study guide — what improved, why, and how (19 December 2026)

For Subir, to study later at your own pace. Simple language. Every section:
**What** changed, **Why** it matters, **How** it works, **Example**.
PR #1 reached 171 tests. PR #2 moved from 185 to 194. This research branch passed 199.
The lost 146-test local checkpoint was never recovered; this branch rebuilds
improvements on the surviving GitHub baseline (`ae5b45e`) with honest limits.

## The one big idea

A RAG system can fail in separate places: finding the right text
(retrieval), having enough evidence (coverage), deciding whether to answer
(abstention), and citing correctly (grounding). Each milestone measures or
fixes one layer separately, so you can tell *where* a failure happened.

## M2 — Duplicate passage IDs in multi-page PDFs

- **What:** Auto passage IDs restarted at `p0001` on every PDF page, so two
  different passages could share one ID. Fixed: one shared counter across
  pages; explicit IDs kept exactly; duplicate explicit IDs now raise a
  clear error.
- **Why:** Citations point to passage IDs. If IDs collide, a citation can
  point to the wrong page — silently.
- **How:** Failing test first (3 tests failed), then a shared used-ID set
  threaded through all pages.
- **Example:** Page 1 ends at `p0003`; page 2 now continues `p0004`, not
  `p0001` again. Bundled corpus IDs unchanged.

## M1 — Evidence coverage (required facts)

- **What:** `evidence.py` scores whether retrieved passages cover the facts
  an answer needs — not just whether one relevant passage appeared.
- **Why:** Recall@K can look perfect while a two-fact answer is missing its
  second fact.
- **How:** Each question lists required facts; a fact can be supported by
  alternative passages (any one) or several passages together (all needed).
  No double counting. Unanswerable questions get recall `None`, never a
  fake 0 or 1.
- **Example:** "Compare A and B" needs fact-A and fact-B. Retrieving only
  fact-A passages = evidence recall 0.5, even if Precision@5 is high.
- **Limit:** Draft labels in `data/evaluation/evidence_labels_draft.json`
  are **pending your human validation** — not human-reviewed yet.

## M3 — Extended Top-K metrics

- **What:** Context precision/recall, redundancy, context token count, and
  latency added to precision/recall/MRR/nDCG.
- **Why:** Bigger K raises recall but costs tokens, latency, and repeated
  text. You need the trade-off numbers, not just recall.
- **Example (validation C01–C08, 100/20, K=5):** BM25 recall 0.917,
  MRR 0.867; dense recall 1.0, MRR 1.0; hybrid recall 1.0, MRR 0.917.
  150/20 reached recall 1.0 at K=3 — observation only, no config change.
- **Limit:** Dense/hybrid used an ONNX MiniLM export (fastembed), same
  model family but not the pinned revision/runtime. Labelled honestly.

## M4 — Chunking: ownership ranges + sentence option

- **What:** Per-word passage-ownership lists replaced by compact ranges;
  sentence-boundary chunking added as opt-in (`strategy="sentence"`),
  default unchanged.
- **Why:** Ownership metadata tells each chunk which passage/page it came
  from. Ranges store the same truth in far less memory.
- **Example:** 10,000 synthetic words: 50 ranges / ~1.2 KB vs 10,000
  entries / ~80.6 KB. These are list sizes only, excluding objects and peak memory.
- **Measurement:** Sentence splitting improved mean validation recall@5
  across configurations (0.921 → 0.972) but reduced Dense and Hybrid at
  100/20 (1.000 → 0.917). Keep fixed words and matching calibration.

## M5 — Reranker evaluation harness

- **What:** Measures candidate-pool recall ceiling, before/after metrics,
  and separates "right passage never retrieved" from "reranker ranked it
  badly". Lexical baseline reranker included.
- **Why:** A reranker cannot fix passages that were never candidates.
  An oracle reordering of 20 candidates gave zero recall@5 headroom for
  Dense and Hybrid at 100/20 on six answerable validation questions.
- **Limit:** Lexical baseline is **not** a cross-encoder; default retrieval
  unchanged.

## M6 — Abstention error analysis + recalibration experiment

- **What:** False-accept / false-abstain counts, answer coverage, balanced
  accuracy at a fixed threshold. Then Experiment A: recalibrate the BM25
  threshold per collection on a separate calibration split.
- **Why:** Answering everything gives unsupported answers; abstaining too
  much skips answerable questions. Both errors must be counted.
- **Example:** Fresh synthetic corpus: preserved threshold 9.107 answered
  0/10 (BM25 score scale is corpus-dependent). Recalibrated 5.014 on
  disjoint calibration questions: held-out answer rate 0.667, unsupported
  0, skipped-answerable 0. No cutoff: unsupported-of-answered 0.333.
- **Limit:** Synthetic, not human-reviewed — a method smoke test, not a
  benchmark. Production calibration untouched.

## M7 — Claim-level grounding prototype

- **What:** `grounding.py` checks citation correctness/completeness and
  flags unsupported claims using deterministic word overlap.
- **Why:** A citation ID existing does not prove the passage supports the
  claim.
- **Measurement:** On 12 synthetic drafts lexical agreement was 5/12
  and MiniLM 6/12. Both accepted five non-full claims. Compare D06
  (negation) and D07 (fee) in [the results](offline_research.md).
  Related words can convey opposite facts. Keep both in research.

## M8 — Evaluation framework decision

- **What:** Decision record: retain the custom evaluator; DeepEval pilot
  pending a live run on the Windows/Ollama host; RAGAS not integrated.
- **Why:** Adopt a framework only on frozen-protocol evidence, not hype.
  See the [Windows diagnostic](windows_pilot.md). There are no live scores.

## M9 — Efficiency profiling

- **What:** `profile_search_components` times encode/dense/BM25/rank.
- **Finding:** Both dense and BM25 scores are needed downstream (hit
  metadata, hybrid RRF, abstention signal), so nothing was skipped.
  Equivalence before/after profiling is tested.
- **Lesson:** Measure first; optimise only with proof nothing breaks.

## M10 — Robustness

- **What:** Heuristic prompt-injection scanner with labelled fixture,
  malformed-input tests (unsupported type, empty, invalid UTF-8, corrupt
  PDF, whitespace-only), fresh synthetic generalisation fixture.
- **Limit:** Scanner flags for review only — not a defence claim. Document
  text stays untrusted. Human-reviewed independent collection still needed.

## M11 — Opt-in index persistence

- **What:** Save/load embeddings + metadata (`manifest.json` +
  `embeddings.npy`, no pickle), fingerprint and model/revision validation,
  incremental add encoding only new chunks. Default in-memory unchanged.
- **Why:** Rebuilding embeddings every start wastes time at scale; loading
  a mismatched index silently is worse — so load validates and rejects
  mismatches. A writer can replace both data and checksum, so use trusted files only.
- **Measurement:** With 10,000 synthetic hashing chunks, a warm cache hit
  took 491.65 ms vs 792.72 ms to rebuild. The app caches only bundled
  documents when explicitly configured. No ANN index is warranted yet.

## M12 — Engineering hardening

- **What:** Config validation fails fast with named errors; Linux + Windows
  setup docs; architecture doc; dependency pins reviewed; CI workflow
  written; final audit cleaned ruff findings in `src/` and `tests/`.
- **Limit:** Verify the current GitHub Actions run before merging.
  CI uses 80 hash pins plus a separately hashed CPU torch wheel.

## How to study this

1. Read `docs/reconciliation_2026-12-18.md` (what survived, what was lost).
2. Read this guide milestone by milestone; open the named file each time.
3. Run `.venv/bin/python -m pytest -q` — expect **199 passed**.
4. Try `docs/interview_qa.md` out loud; answers use only real work above.
5. Your next real step: replace placeholder examples with cited spans for owner review.
