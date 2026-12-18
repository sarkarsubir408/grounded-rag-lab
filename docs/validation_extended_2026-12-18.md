# Validation-split extended metrics run — 18 December 2026

Live run, BM25 only. Dense/hybrid NOT run: sentence-transformers/torch is
not installed in the local recovery venv (full install previously hit a
torch disk error); no dense/hybrid numbers are fabricated. Validation split
only (C01–C08, 6 answerable / 2 unanswerable); held-out test split unused,
no tuning on it. Calibration artifacts and thresholds preserved.
Machine-readable results: `reports/validation_extended_2026-12-18.json`
(reproduce: `python scripts/run_validation_extended.py`).
Latency = median of medians per query, milliseconds, including BM25 index
rebuild per search call (small corpus; environment-dependent).

## BM25 macro results (answerable validation queries)

| Config | K | Precision | Recall | Hit | MRR | nDCG | CtxPrec | CtxRecall | Redundancy | CtxTokens | Latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 100/20 | 1 | 0.833 | 0.583 | 0.833 | 0.833 | 0.833 | 0.833 | 0.583 | 0.000 | 94.3 | 1.81 |
| 100/20 | 3 | 0.389 | 0.750 | 0.833 | 0.833 | 0.755 | 0.389 | 0.750 | 0.158 | 271.0 | 1.81 |
| 100/20 | 5 | 0.300 | 0.917 | 1.000 | 0.867 | 0.835 | 0.300 | 0.917 | 0.141 | 466.5 | 1.81 |
| 100/20 | 10 | 0.167 | 1.000 | 1.000 | 0.867 | 0.871 | 0.167 | 1.000 | 0.217 | 936.3 | 1.81 |
| 150/20 | 3 | 0.611 | 1.000 | 1.000 | 0.917 | 0.922 | 0.611 | 1.000 | 0.146 | 381.5 | 1.76 |
| 150/20 | 5 | 0.367 | 1.000 | 1.000 | 0.917 | 0.922 | 0.367 | 1.000 | 0.133 | 666.5 | 1.76 |
| 100/0 | 5 | 0.233 | 0.833 | 1.000 | 0.875 | 0.788 | 0.233 | 0.833 | 0.068 | 488.5 | 1.61 |
| 100/40 | 5 | 0.333 | 0.750 | 1.000 | 0.867 | 0.760 | 0.333 | 0.750 | 0.228 | 464.5 | 2.16 |

Full table (all configs × K=1/3/5/10) in the JSON report. Reading: on these
6 answerable validation questions BM25 150/20 reaches full recall already
at K=3 with fewer context tokens than 100/20 at K=5; overlap 40 raises
redundancy (0.228 at K=5) without recall benefit. This is a tiny validation
set — observation only, NO configuration change adopted; any change would
need more labelled data and abstention recalibration.

## Abstention analysis on validation (in-sample)

Preserved BM25 threshold 9.107 (100/20, top-5 signal), not recalibrated:
answered 7/8, coverage 0.875, false-accept 1 (C06, rate 0.5 of
unanswerable), false-abstain 0, balanced accuracy 0.75. The threshold was
derived from these same 8 questions, so this is in-sample error analysis,
not generalisation evidence.

## Fresh synthetic generalisation fixture

`data/evaluation/generalisation_synthetic.json`: 4 diverse fictional
documents (cooking, astronomy, finance, garden incl. a prompt-injection
segment), 10 synthetic labelled questions (direct/paraphrase/multi-passage/
unanswerable/ambiguous). NOT human-reviewed, NOT a benchmark claim.
BM25 100/20 K=5 answerable macro: precision 0.25, recall 1.0, hit 1.0,
MRR 0.929, nDCG 0.947, redundancy 0.0, context tokens 213.
Abstention transfer check at the preserved BM25 threshold 9.107: answered
0/10 — all 7 answerable falsely abstained, 0 false accepts, balanced
accuracy 0.5. BM25 score scale is corpus-dependent; the original-corpus
threshold does not transfer to this small fresh collection. Per-collection
recalibration would be required before generation on a new corpus; no
recalibration/tuning was performed here.

## Limitations

BM25 only; 6 answerable validation questions; synthetic fixture labels not
human-reviewed; latency includes index rebuild; context tokens are
whitespace approximation. Dense/hybrid validation run remains pending a
working sentence-transformers install (CI / Windows host).
