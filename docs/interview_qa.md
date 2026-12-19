# Interview Q&A prep — based only on implemented work

Use these as study notes. Distinguish your own decisions and verification
from AI-assisted implementation. The research branch passed 199 tests.

## 1. Tell me about your RAG project.

Grounded RAG Lab: a small, inspectable RAG study — six-document corpus,
25 owner-approved questions (8 validation, 17 held-out), dense + BM25 +
hybrid RRF retrieval compared across chunk sizes, calibrated abstention,
and generation gated behind per-request authorization (OpenAI or local
Ollama Qwen3). I focus on evaluation: knowing *where* the system fails.

## 2. How do you evaluate retrieval?

Layered. Ranking: Precision@K, Recall@K, MRR, nDCG. Evidence: required-
facts evidence recall — a two-fact question needs both facts covered,
alternatives and multi-passage support handled, no double counting.
Context cost: context precision/recall, redundancy, token count, latency.
On validation (100/20, K=5): dense recall 1.0 / MRR 1.0, hybrid 1.0 /
0.917, BM25 0.917 / 0.867. Small corpus, so I report it as descriptive,
not a universal claim.

## 3. Dense vs BM25 vs hybrid — when does each win?

BM25 is exact-term and fast (~1.8 ms here incl. index rebuild) but its
score scale is corpus-dependent. Dense captures paraphrase; here it ranked
best on validation. Hybrid RRF fuses ranks without score calibration, but
on this set it sat between the two — fusion is not automatically better;
measure it. Caveat: my dense run used an ONNX MiniLM export, same family
as the pinned model, not the pinned revision — I label that.

## 4. How does abstention work? Why not just answer everything?

A retrieval-signal threshold calibrated on validation questions only;
below it, the system abstains instead of hallucinating. I count both
errors: false accepts (unsupported answers) and false abstains (skipped
answerable questions), plus balanced accuracy. Key finding: the BM25
threshold did not transfer to a fresh corpus (0/10 answered) because BM25
scores are corpus-dependent. Per-collection recalibration on a disjoint
calibration split fixed it on synthetic held-out data: skipped-answerable
0.5 → 0, unsupported stayed 0. Synthetic fixture — method proof, not a
benchmark; human-reviewed data is the next step.

## 5. How do you prevent tuning on the test set?

Splits are disjoint by construction: calibration questions never appear in
held-out evaluation, thresholds are chosen on validation only, and I
report held-out descriptively without selecting configs on it. Experiment
A used separate RC (calibration) and RH (held-out) question IDs.

## 6. Chunking strategy?

Default fixed-word 100/20 with passage/page ownership metadata. I replaced
per-word ownership lists with ranges — equivalence-tested, ~80.6 KB →
~1.2 KB in shallow list sizes on 10k words, excluding objects. Sentence-boundary chunking exists
as opt-in; I won't make it default until validation shows benefit and
abstention is recalibrated, because chunking changes invalidate
calibration.

## 7. Would a reranker help?

At 100/20 the best possible reorder of 20 candidates added zero recall@5
to Dense or Hybrid on six answerable validation queries. BM25 had 0.083
headroom. A cross-encoder could still change rank order. There's too little
evidence here to justify its cost.

## 8. How do you check citations actually support answers?

Production checks source IDs for integrity. In a separate draft comparison,
lexical overlap agreed with 5 of 12 synthetic claim labels and MiniLM with
6. Both incorrectly accepted five claims, including a changed fee. This
illustrates the gap between similarity and factual support. DeepEval
remains blocked before live Windows scoring.

## 9. Tell me about a bug you found.

Multi-page PDFs restarted auto passage IDs at `p0001` per page — duplicate
IDs, so citations could point to the wrong page silently. I wrote failing
tests first, fixed with a shared counter, preserved explicit IDs, and made
duplicate explicit IDs an explicit error. Corpus IDs and fingerprint
unchanged; tests 77 → 80 for that increment.

## 10. Security / robustness?

Generation is off by default and needs per-request authorization;
credentials stay out of the repo; config errors fail fast with named
messages. Document text is untrusted: a heuristic prompt-injection scanner
flags suspicious passages for review — I don't claim it as a defence.
Malformed inputs (corrupt PDF, invalid UTF-8, empty files) are tested to
fail cleanly. Index persistence uses manifest + `.npy`, no pickle, with
fingerprint/model validation on load.

## 11. What would you do at larger scale?

Measure first. Persistence is opt-in already with incremental add; a
vector DB/ANN is unjustified at six documents. Profiling showed both dense
and BM25 scores are consumed downstream, so I didn't skip computation for
a fake speedup. For 10,000 synthetic chunks with a hashing encoder, full warm
cache lookup was 1.61× faster than rebuilding. That measures start-up
work after model load. It tells us nothing about ANN search precision.

## 12. Biggest limitation / next step?

Dataset size and label review. Eight validation questions cannot establish
generalisation, and my new evidence labels are draft pending my own human
validation — I refuse to auto-approve ground truth. Next I need real passage-based labels and independent review.
The Windows pilot needs a safe diagnosis of blocked process attempts first.

## Numbers to remember

- Tests: 77 baseline → 131 at handoff → 171 after PR #1 → 194 after PR #2 audit → **199** on research.
- Validation 100/20 K=5: dense R 1.0/MRR 1.0; hybrid 1.0/0.917; BM25 0.917/0.867.
- Abstention thresholds (provisional): dense/hybrid 0.5587, BM25 9.107.
- Recalibration: 9.107 → 5.014 (synthetic); skipped-answerable 0.5 → 0.
- Ownership lists only: 10,000 entries/80,560 B → 50 ranges/1,200 B.
