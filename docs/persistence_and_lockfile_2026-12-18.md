# Persistence wiring + hash lockfile (18 Dec 2026)

Branch `feature/headroom-chunking-measurement` (PR #2), engineering
hygiene increment. No default, calibration, benchmark or held-out change.

## Opt-in index cache (M11)

- `src/rag_portfolio/index_cache.py`: `get_or_build_index` loads a saved
  index only when the cache entry name (hash of exact chunk set +
  embedding model/revision) matches **and** loaded records equal the
  requested chunks. Corrupt/mismatched entries rebuild and report
  `rebuilt-after-cache-miss`; they are never trusted silently.
- Set `RAG_INDEX_CACHE_DIR` to cache the bundled corpus. Uploads always
  stay in memory. Keys include all provenance fields. Old keys will miss.
  Unavailable paths or linked entries fall back to memory.
- Use a private local directory. A writer who can replace both vectors
  and their checksum can forge a valid entry. Staging files before
  replacement reduces accidental damage but provides no authentication.

### Load vs rebuild measurement

Synthetic scaling corpus (~80 words/chunk, not human-reviewed), median
of 3, `scripts/run_persistence_benchmark.py`,
`reports/persistence_load_vs_rebuild_2026-12-18.json`. Encoder was a
deterministic 384-dim hashing encoder because the fastembed ONNX model
download timed out in the original experiment. These timings measure
raw loads. They establish no bound on transformer or warm-hit speedup.

| Chunks | Rebuild ms | Save ms | Load ms | Load speedup | Cache size |
|---:|---:|---:|---:|---:|---:|
| 100 | 16.68 | 2.73 | 5.46 | 3.05x | 254,297 B |
| 1,000 | 180.53 | 26.96 | 58.69 | 3.08x | 2,542,998 B |
| 5,000 | 854.62 | 159.54 | 316.68 | 2.70x | 12,731,017 B |

Raw loads include BM25 rebuild and fingerprint validation. The updated
script measures a warm hit separately, including key and record checks,
uses the actual benchmark encoder identity and writes a fresh JSON under
`reports/local/`. Pass `--sizes 100 1000 5000` and optionally
`--fastembed` with the optional ONNX model available. Keep caching opt-in.

## Hash lockfile (M12)

CI uses a clean Linux x86_64 Python 3.11 environment. The CPU wheel
has a separate hash pin. Installing it without dependencies lets the
80-package lock supply its dependencies and Ruff. The earlier 84-pin
file also included cuda-bindings, cuda-pathfinder, cuda-toolkit and triton.

```sh
python -m pip install --require-hashes --no-deps --index-url https://download.pytorch.org/whl/cpu -r requirements.torch-cpu.txt
python -m pip install --require-hashes -r requirements.lock.txt
python -m pip check
python -c "import torch; assert torch.__version__ == '2.16.0+cpu' and torch.version.cuda is None"
```

For an intentional refresh, verify the Linux CPython 3.11 wheel hash
against the official PyTorch CPU index. Generate a candidate with
`uv pip compile` using the CPU backend, then review the diff and repeat
the clean install, lint and tests before replacing the checked-in lock.

```sh
echo 'ruff==0.17.8' | uv pip compile requirements.txt requirements.torch-cpu.txt - --python-version 3.11 --torch-backend cpu --generate-hashes --no-emit-package torch -o candidate.lock.txt
```

Other platforms require their own resolution.
