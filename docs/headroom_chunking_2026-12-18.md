# Candidate-pool headroom + sentence-chunking measurement (18 Dec 2026)

Branch `feature/headroom-chunking-measurement` from `main` `64d84de`
(171 tests). Validation split only (C01–C08, 6 answerable); held-out
test split never used. Dense/hybrid via optional fastembed 0.10.0
ONNX MiniLM (revision not pinned, labelled as such; Codex previously
reproduced validation rankings with both runtimes). No default,
calibration, or held-out change. Reproduce:
`python scripts/run_headroom_chunking.py` writes a new timestamped file
under `reports/local/`. Compare with the original
`reports/headroom_chunking_2026-12-18.json`.

## 1. Reranker headroom (fixed-word chunking)

Oracle = best possible reordering of the candidate pool (relevant
first). It is an upper bound for any reranker on the same pool.

Production configuration 100/20 (27 chunks; pool-20 = 74% of corpus):

| Method | Recall@5 | Pool-10 ceiling | Pool-20 ceiling | Oracle recall@5 | Recall headroom | MRR@5 → oracle | nDCG@5 → oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.917 | 1.000 | 1.000 | 1.000 | **+0.083** | 0.867 → 1.000 | 0.835 → 1.000 |
| Dense | 1.000 | 1.000 | 1.000 | 1.000 | **0.000** | 1.000 → 1.000 | 0.987 → 1.000 |
| Hybrid | 1.000 | 1.000 | 1.000 | 1.000 | **0.000** | 0.917 → 1.000 | 0.921 → 1.000 |

- The only recall headroom at 100/20 is BM25 question C05 (relevant
  chunks at ranks 5 and 6). Dense and hybrid already retrieve every
  relevant chunk in the top 5, so **no reranker can improve
  recall@5** for them on this data; only ordering (MRR/nDCG) could
  improve, by at most +0.083 MRR (hybrid) / +0.013 nDCG (dense).
- Other configurations show headroom only where base retrieval is
  weaker (100/40: BM25 +0.194, hybrid +0.111, dense +0.056;
  100/0: BM25/dense +0.083, hybrid 0; 150/20: 0 everywhere). That is
  an argument for the better base configuration, not for a reranker.
- The existing lexical-overlap reranker baseline actively hurts at
  100/20 pool-20: recall@5 0.917 → 0.750 (BM25) and 1.000 → 0.750
  (dense/hybrid). It must not be enabled.
- Caveat: the corpus is tiny (18–37 chunks per configuration), so a
  pool of 20 covers most of it and ceilings are near-trivial. This
  measurement rules out reranker value *here*; it says nothing about
  a larger corpus, where headroom must be re-measured.

**Decision (M5): cross-encoder reranker NOT justified now.** Zero
recall headroom at the production configuration for dense/hybrid,
negative lexical baseline, tiny corpus. Revisit only on a larger
human-reviewed collection where pool recall exceeds top-5 recall.

## 2. Sentence vs fixed-word chunking (recall@5, 6 answerable)

| Config | Method | Fixed-word | Sentence | Δ |
|---|---|---:|---:|---:|
| 100/20 | BM25 | 0.917 | 1.000 | +0.083 |
| 100/20 | Dense | 1.000 | 0.917 | −0.083 |
| 100/20 | Hybrid | 1.000 | 0.917 | −0.083 |
| 150/20 | BM25 / Dense / Hybrid | 1.000 | 1.000 | 0 |
| 100/0 | BM25 | 0.833 | 0.917 | +0.083 |
| 100/0 | Dense / Hybrid | 0.917 | 1.000 | +0.083 |
| 100/40 | BM25 | 0.750 | 0.917 | +0.167 |
| 100/40 | Dense | 0.889 | 1.000 | +0.111 |
| 100/40 | Hybrid | 0.833 | 1.000 | +0.167 |

Mean over the 12 configuration×method cells at K=5: sentence
recall 0.972 vs fixed-word 0.921, nDCG 0.926 vs 0.881, redundancy
0.142 vs 0.182, context tokens 486 vs 515. Sentence wins 7 cells,
ties 3, loses 2 — and both losses are at the production
configuration 100/20 with dense/hybrid, the strongest current
setup. At 100/20 sentence also lowers dense recall@3 (1.000 →
0.917). Chunk counts are similar (25 vs 27 at 100/20).

**Decision (M4a): keep sentence chunking opt-in; do NOT adopt as
default.** The average gain comes from weaker configurations,
production dense/hybrid gets worse, six questions cannot support a
default change, and adoption would invalidate abstention
calibration (recalibration required). Revisit with human-reviewed
evidence labels (M1) on a larger collection.

## Next

M1 human evidence-label validation (owner judgement, one example at
a time) remains the highest-value step; it unlocks evidence-aware
versions of both measurements above.
