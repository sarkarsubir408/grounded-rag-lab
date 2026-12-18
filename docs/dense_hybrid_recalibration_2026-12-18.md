# Dense/hybrid validation + abstention recalibration experiment A (18 Dec 2026)

## Dense/hybrid validation run — done via lightweight ONNX encoder

Blocker resolved without torch: optional `fastembed==0.10.0` runs the ONNX
export of `sentence-transformers/all-MiniLM-L6-v2`
(`Qdrant/all-MiniLM-L6-v2-onnx`, 384-dim). Caveat: this is the same model
family/dimension as the pinned sentence-transformers model but **not the
pinned revision/runtime** (fastembed does not pin the export revision), so
numbers are labelled with this runtime and not claimed identical to
sentence-transformers. Supporting evidence they are very close: the C03
dense signal was 0.558692 vs the preserved threshold 0.5586917400360107
derived with the pinned model. Core `requirements.txt` pins unchanged;
fastembed is optional (`pip install fastembed==0.10.0`).

Validation split only (C01–C08, 6 answerable / 2 unanswerable); held-out
test split never used. Full K=1/3/5/10 × 4 chunk configs × dense/hybrid in
`reports/dense_hybrid_recalibration_2026-12-18.json`; reproduce with
`scripts/run_dense_hybrid_recalibration.py`. Latency = median search time
including query encoding, excluding index build (recorded separately).

Headline (100/20):

| Method | K | Precision | Recall | MRR | nDCG | Redundancy | Context tokens | Latency ms |
|--------|---|-----------|--------|-----|------|------------|----------------|------------|
| dense | 3 | 0.556 | 1.000 | 1.000 | 0.987 | 0.201 | 275.5 | ~5.2 |
| dense | 5 | 0.333 | 1.000 | 1.000 | 0.987 | 0.223 | 475.5 | ~5.2 |
| hybrid | 3 | 0.444 | 0.833 | 0.917 | 0.833 | 0.130 | 281.2 | ~5.1 |
| hybrid | 5 | 0.333 | 1.000 | 0.917 | 0.921 | 0.232 | 463.8 | ~5.1 |
| bm25 (earlier run) | 5 | 0.300 | 0.917 | 0.867 | 0.835 | 0.141 | 466.5 | ~1.8 incl. index rebuild |

Other configs: dense 150/20 recall 1.0 at K=3 (627 tokens at K=5);
100/0 dense recall 0.917; 100/40 dense recall 0.889 with redundancy 0.285
at K=5. Observations only on 6 answerable questions — no config/default
change adopted.

Abstention at preserved thresholds (100/20, top-5 signal, **in-sample** —
thresholds derived from these same 8 questions): dense and hybrid both
answered 6/8, false-accept 0, false-abstain 0, balanced accuracy 1.0.
Not generalisation evidence.

## Experiment A: per-collection abstention recalibration

Design frozen in `src/rag_portfolio/recalibration.py`: same retriever
(BM25, 100/20, top-5 max-score signal), same new collection, three
policies on a held-out split never used for calibration. Fixture
`data/evaluation/abstention_recalibration_synthetic.json`: 8 diverse
fictional documents, 24 synthetic labelled questions (calibration
RC01–RC12: 8 answerable/4 unanswerable; held-out RH01–RH12: 8/4).
**Synthetic, NOT human-reviewed, NOT a benchmark claim.**

Recalibrated threshold from calibration split only: **5.014**
(balanced accuracy 1.0 in calibration) vs original preserved **9.107**.

Held-out results (12 questions):

| Policy | Answered | Answer rate | Unsupported (of answered) | Unsupported (of unanswerable) | Skipped answerable |
|--------|----------|-------------|---------------------------|-------------------------------|--------------------|
| No cutoff | 12 | 1.000 | 4 (0.333) | 4/4 (1.000) | 0/8 (0.000) |
| Original threshold 9.107 | 4 | 0.333 | 0 (0.000) | 0/4 (0.000) | 4/8 (0.500) |
| Per-collection recalibrated 5.014 | 8 | 0.667 | 0 (0.000) | 0/4 (0.000) | 0/8 (0.000) |

Interpretation: on this synthetic fixture, per-collection recalibration
recovered all answerable questions the transferred threshold skipped,
with no unsupported answers — while no cutoff answered everything
including all 4 unanswerable. Small synthetic sample; the method, not
the threshold value, is the takeaway. A human-reviewed independent
collection is still needed before any production claim. Preserved
calibration artifacts unchanged.

## Tests

126 → **131 passed** (+5 in `tests/test_dense_hybrid_recalibration.py`).
Ruff clean on new/changed source and tests (one pre-existing unused
import in `validation_run.py` removed). CI workflow still local only
(workflow permission missing).
