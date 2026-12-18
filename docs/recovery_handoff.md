# Grounded RAG Lab recovery handoff

Use the public baseline commit `ae5b45e4f9ff5e5b36f06a13cc14074495a823d1`. It passed **77 tests in 4.67 seconds** in a fresh offline recovery run. The later historical checkout was `9d5731e4f37a1477e3e691fb5020bf365535a146`. Its Git objects and separate milestone experiment directories are still missing.

## What was recovered

The owner-supplied Windows pilot archive matched SHA-256 `da2b6795f5d616c2eab1b7813fa34ae9ca9a4aaea636a10cefce6a94cb19a5ba`. Archive CRCs and all ten pilot manifest entries matched. The archive holds the six-case pilot, its offline wheelhouse, and the original regression log. The larger Windows archive inventory shows the same pilot layout plus an installed virtual environment and a local run directory. The owner inspected the local run directory and supplied its only JSON record, execution_failure.json.

The December 14, 2026 regression log records **146 passed in 8.29 seconds** with zero outbound attempts. It covered 95 repository tests, 5 Milestone 1 tests, 8 Phase 3 tests, 10 Milestone 4 tests, 6 Milestone 5 tests, 7 Milestone 6 tests, and 15 Milestone 7 tests. It is archived evidence. The public checkout reproduces only the 77-test baseline.

## Resume work

- Reuse any recovered owner-reviewed evidence labels after verifying exact cited spans against the corpus. The six saved pilot cases are a previously viewed subset with owner-approved, AI-assisted labels.
- Prioritize recovering the Milestone 2 multi-page PDF provenance fix and regressions. If the original commit remains unavailable, label any replacement as a reconstruction and verify its behavior independently.
- Carry forward the recorded Milestone 3 and 4 decisions. Retain production K=5, fixed-word chunking, per-word ownership and the existing abstention calibration. Leave the ten reserved Milestone 4 questions unscored.
- Retain the shipped citation integrity check. Keep the Milestone 6 lexical gate and Milestone 7 MiniLM comparison as research. Preserve ARCH-01 as a separate archive investigation.
- For the six-case Milestone 8 pilot, use the owner's matching Windows archive and its README. It contains the locked Python 3.11 wheelhouse, preflight, scoring and audit scripts. Run with the existing local Qwen3 4B model and Ollama, using the two frozen comparison paths. The archive documents nine mocked harness checks. The Windows run stopped in pinned API preflight on 14 December 2026 at 16:00:45 UTC. The failure record lists three blocked subprocess.Popen attempts and no socket or DNS attempt. It does not identify the subprocess callers. There are no six-case scores from that run. Identify the callers without relaxing the offline controls before attempting another run. The 24-case confirmation remains unverified.

Full restoration requires the original Git history and the separate milestone inputs, tests, results and manifests. Keep owner-supplied cases, detailed evaluation outputs and environment files in private recovery storage. This handoff records recovery evidence and next steps for a separately reviewed implementation.
