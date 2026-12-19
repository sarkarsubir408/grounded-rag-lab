# Investigation register

Single tracker for improvement investigations (Master Prompt §7). One row per
investigation; do not duplicate. Includes PR #2 audit and separate offline research. See
`docs/reconciliation_2026-12-18.md` for context.

| ID | Problem / limitation | Priority | Status | Next action |
|----|----------------------|----------|--------|-------------|
| M1 | No required-facts / evidence-recall layer; later label set lost | High | **Layer implemented** (`evidence.py`, draft fixture); labels pending owner human validation | Replace example_doc placeholders with exact corpus spans for owner review |
| M2 | Duplicate auto passage IDs across PDF pages; explicit-ID collisions | Medium | **Done** (PR #1, 3 new tests) | Preserve regression checks |
| M3 | Top-K lacks evidence recall, context precision/recall, redundancy, token/latency | High | **Live BM25 + dense/hybrid validation runs done** 18 Dec (K=1/3/5/10, 4 configs; dense/hybrid via optional fastembed ONNX MiniLM, revision not pinned — `docs/dense_hybrid_recalibration_2026-12-18.md`); 100/20 K=5 dense/hybrid recall 1.0 | Owner label validation; no held-out tuning; pinned-revision rerun optional |
| M4a | Fixed-word chunking only | Medium-High | **Sentence strategy opt-in; benefit measured 18 Dec** (`docs/headroom_chunking_2026-12-18.md`): mean recall@5 0.972 vs 0.921 over 12 cells, but production 100/20 dense/hybrid recall 1.000 → 0.917; **decision: keep opt-in, do not adopt** | Revisit with M1 human labels on larger collection; adoption needs recalibration; token/recursive still pending |
| M4b | Per-word passage ownership tracking | Low | **Done** (range ownership adopted; metadata equivalence tested vs per-word reference; synthetic 10k words: 50 ranges/1,200 shallow bytes vs 10,000 entries/80,560 bytes, build time similar ~0.43 vs 0.41 ms) | Monitor at larger corpus scale |
| M5 | No reranker; candidate-pool headroom unknown | Medium-High | **Headroom measured 18 Dec** (`headroom.py`, `docs/headroom_chunking_2026-12-18.md`): at production 100/20 dense/hybrid recall@5 already 1.000, oracle pool-20 headroom 0.000 (BM25 +0.083, one query); lexical baseline hurts (→0.750); **decision: cross-encoder not justified now** | Re-measure on larger human-reviewed collection where pool recall > top-5 recall |
| M6 | Provisional abstention, tiny calibration set | High | **Experiment A done** 18 Dec: synthetic calibration/held-out splits disjoint; recalibrated BM25 5.014 vs original 9.107; held-out skipped-answerable 0 vs 0.5, unsupported 0 both, no-cutoff unsupported-of-answered 0.333; calibration unchanged | Human-reviewed independent collection before any production claim |
| M7 | Citation-ID existence ≠ semantic support | High | [Synthetic draft comparison](offline_research.md) lexical 5/12, MiniLM 6/12, five false accepts each | Retain ID integrity check. Human claim and link judgments needed |
| M8 | RAGAS/DeepEval decision pending; pilot never ran live | Medium | **Decision recorded** (`docs/evaluation_framework_comparison.md`): retain custom evaluator, DeepEval pilot pending Windows/Ollama host, RAGAS not integrated | [Diagnose](windows_pilot.md) three blocked process events on Windows. Ten manifest files and 83 wheels matched. Live scoring blocked |
| M9a | Both dense+BM25 scores always computed | Medium | **Profiled** (`profile_search_components`); both scores required downstream (hit metadata, RRF, abstention signal) so none skipped; equivalence tested | Optimise only with metadata-preserving change + equivalence tests |
| M9b | Embedding model/revision compatibility | Medium | Partial | Keep fingerprint invalidation; test model-change path |
| M10 | No fresh-collection / prompt-injection / malformed-input suite | High | **Utilities implemented** (`robustness.py` heuristic injection scanner + fixture evaluation; malformed-input error tests); fresh synthetic diverse fixture evaluated (10 synthetic labelled Qs, not human-reviewed); human-reviewed independent collection still pending | [Independent collection protocol](independent_collection.md) proposed. Human review pending |
| M11 | In-memory index only | Conditional | **Opt-in persistence prototype** (`persistence.py`: manifest+embeddings.npy, no pickle, fingerprint + model/revision validation, incremental add encoding only new chunks; default in-memory unchanged) **Wired opt-in 18 Dec** (`index_cache.py` + `RAG_INDEX_CACHE_DIR`, exact chunk/model match required, corrupt entries rebuild; load-vs-rebuild measured synthetic 100/1k/5k chunks, raw load 2.7-3.1x faster than hashing-encoder rebuild in original run only, uploads bypass cache, `docs/persistence_and_lockfile_2026-12-18.md`) | [Warm hits measured](offline_research.md) including key checks. 1.61× at 10k hashing, 261.61× at 500 ONNX. Keep private and opt-in |
| M12 | CI, configuration and documentation | Medium-High | Python 3.11 local audit 131 → 171 passed, Ruff clean. **Hash lockfile added 18 Dec** (`requirements.lock.txt`, 80 pins after audit plus separately hashed CPU torch, Python 3.11; CI installs `--require-hashes`). See [Actions](https://github.com/sarkarsubir408/grounded-rag-lab/actions) for remote status. | PR #2 both green at 7535794 (194 tests). Research branch 199 local passes. Refresh lock on dependency changes. |
| ARCH-01 | Four zero-filled historical M3 files | Separate | Open, originals unavailable | Preserve originals if recovered. Do not infer missing values. |

### PR #1 audit follow-up

M2 reserves later explicit IDs and retains mixed-document positions. M3 counts
unique chunk gains. M5 reports post-ranking misses by K separately from empty
relevant pools. M6 validates question identity and session configuration and
uses five results for the gate even with smaller reporting K. M7 counts distinct
claim-source links. M9 measures whole-trial medians. M10 renders answers and
passages as text and rejects incomplete OpenAI output. M11 rejects changed
vector dtype and malformed records. The checksum cannot authenticate an index.
M1 examples remain drafts. No held-out selection or calibration updates.

Dependencies: M1 labels → M3/M5/M6/M7 metrics; M2 provenance before
relabelling; chunking/reranker/embedding changes invalidate M6 calibration;
M7 before M8 comparison is meaningful; M11 only at scale.
