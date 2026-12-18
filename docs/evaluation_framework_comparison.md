# M8 — Evaluation framework comparison (decision record)

Date: 18 December 2026. Status: **retain the custom evaluator; DeepEval
pilot pending on the Windows/Ollama host; RAGAS not integrated.**

This record consolidates the surviving pilot evidence after the later
146-test local checkpoint was lost. It makes no new live-scoring claim.

## Surviving evidence

- Controlled DeepEval pilot status (14 Dec 2026): blocked before live
  scoring because the cloud workspace had no Ollama executable/model and
  no connection to `127.0.0.1:11434`; the Windows Ollama host is
  separate. No alternate judge was substituted.
- DeepEval 4.3.7 installed in a separate Python 3.11 environment; nine
  offline checks passed with mocked DAG responses (schema handling,
  verdict/reason preservation, transport settings, uncited-text
  exclusion, quote attribution, truncation, blocked outbound DNS,
  malformed-decision scoring). Mock checks prove harness behaviour only;
  they are not Qwen3 scores and not a comparative result.
- Windows x64 CPython 3.11 lock: 83 packages, hash-verified wheels,
  offline wheelhouse resolution. Live installer/Ollama path still
  requires execution on that host.
- The owner subsequently reported a Windows preflight failure with three
  blocked `subprocess.Popen` events. The initiator and network intent remain
  unknown. No live scoring was demonstrated.
- Six pilot inputs copied from the owner-approved, AI-assisted Milestone 7 set;
  intended 16 local judge calls per path; frozen protocol with
  temperature 0, seed 714, counterbalanced review cards.
- Decision on record at checkpoint: retain custom evaluator pending
  local pilot results. ARCH-01 remains a separate open investigation.

## Decision matrix

| Criterion | Custom evaluator (current) | DeepEval | RAGAS |
|---|---|---|---|
| Deterministic retrieval metrics (P/R/MRR/nDCG, evidence recall) | Implemented, unit-tested, offline | Not its focus | Context precision/recall exist, judge-dependent variants |
| Faithfulness / answer relevance | Lexical claim-grounding prototype only, not semantic proof | DAG/GEval-style judge metrics | Faithfulness/answer-relevancy judge metrics |
| Citation correctness/completeness | Lexical prototype; ID existence validated in app | Custom DAG possible (pilot design) | No direct citation-support metric |
| Local Ollama compatibility | No judge needed for deterministic layers | Pilot designed for local Qwen3; live run pending | Possible via custom LLM config; not tested here |
| Reproducibility | Fully deterministic, seeded where synthetic | Judge variance; frozen protocol mitigates | Judge variance; untested here |
| Cost | Zero API cost | Local compute + maintenance | API or local compute; untested |
| Integration complexity | Already in repo | Separate env + Windows bundle survives | New dependency, no surviving harness |
| Human-validation alignment | Labels owner-reviewed; draft labels pending | Agreement vs human labels is the pilot question | Unknown |

## Decision

1. **Retain custom evaluator** as the authoritative deterministic layer.
2. **DeepEval: pilot pending.** Rerun the surviving bundle on the
   Windows host with local Ollama Qwen3; adopt only if judge agreement
   with human-reviewed cases, false accept/reject rates, trace
   completeness and audit effort beat the direct-judge path under the
   frozen protocol.
3. **RAGAS: not integrated.** No surviving harness or evidence; adding
   it now would duplicate judge-based metrics before the DeepEval pilot
   answers whether a judge framework helps at all. Revisit only if the
   pilot shows judge evaluation is worthwhile and RAGAS covers a gap
   DeepEval does not.
4. Deterministic retrieval/evidence/abstention metrics are preserved
   regardless of any judge-framework outcome; judge scores never replace
   them and never tune against the held-out split.
