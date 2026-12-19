# Persistence wiring + hash lockfile (18 Dec 2026)

Branch `feature/headroom-chunking-measurement` (PR #2), engineering
hygiene increment. No default, calibration, benchmark or held-out change.

## Opt-in index cache (M11)

- `src/rag_portfolio/index_cache.py`: `get_or_build_index` loads a saved
  index only when the cache entry name (hash of exact chunk set +
  embedding model/revision) matches **and** loaded records equal the
  requested chunks. Corrupt/mismatched entries rebuild and report
  `rebuilt-after-cache-miss`; they are never trusted silently.
- App wiring: set `RAG_INDEX_CACHE_DIR=<local dir>` to enable. Unset
  (default) = previous in-memory build, no disk writes.
- Trust boundary unchanged: use only a directory you control; the
  fingerprint detects corruption/mismatch, it is not authenticity
  against a malicious writer.

### Load vs rebuild measurement

Synthetic scaling corpus (~80 words/chunk, not human-reviewed), median
of 3, `scripts/run_persistence_benchmark.py`,
`reports/persistence_load_vs_rebuild_2026-12-18.json`. Encoder was a
deterministic 384-dim hashing encoder because the fastembed ONNX model
download timed out in this environment; load/save/BM25 costs are real,
rebuild encode cost is far below a real transformer, so the speedup is
a conservative lower bound. Rerun with `--fastembed` where the model is
available for transformer-realistic rebuild times.

| Chunks | Rebuild ms | Save ms | Load ms | Load speedup | Cache size |
|---:|---:|---:|---:|---:|---:|
| 100 | 16.68 | 2.73 | 5.46 | 3.05x | 254,297 B |
| 1,000 | 180.53 | 26.96 | 58.69 | 3.08x | 2,542,998 B |
| 5,000 | 854.62 | 159.54 | 316.68 | 2.70x | 12,731,017 B |

Load includes BM25 rebuild from chunk text plus fingerprint validation,
which dominates load time at scale; embedding encode dominates real
rebuilds, so the practical cache benefit with MiniLM is larger than
shown. Decision: keep opt-in; default stays in-memory (bundled corpus
is 27 chunks, cache complexity unjustified by default).

## Hash lockfile (M12)

- `requirements.lock.txt`: 84 packages, hash-verified transitive lock
  for Python 3.11, generated with `uv pip compile --generate-hashes`
  from `requirements.txt` + `ruff==0.17.8`.
- `torch` and its `nvidia-*` CUDA dependencies are intentionally
  excluded: CI installs `torch==2.16.0+cpu` from the PyTorch CPU index
  first, avoiding multi-GB CUDA wheels. Regeneration command is in the
  lockfile header.
- CI now installs with `pip install --require-hashes -r
  requirements.lock.txt`, so the lock is verified on every run.
- Limitation: lock resolved for the CI platform (Linux x86_64,
  Python 3.11); other platforms may need regeneration.
