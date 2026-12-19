# Independent collection protocol for owner review

Design only. No material collected, no labels approved and no scoring.
This tests transfer to one new collection and adaptation within it. It
cannot establish broad generalisation.

1. Select at least 12 licensed, traceable documents from a different domain.
   Record source URL, permission, date, file digest, stable document and
   passage IDs, pages and exact spans. Exclude personal data, prior corpus
   variants, viewed questions, synthetic fixtures and all reserved material.
   Do not open the ten reserved M4 questions to design or score examples.
2. Group near duplicates, paraphrases, related document versions, shared
   facts and multi-document dependencies before allocation. Assign entire
   groups to either calibration or confirmation. Keep one fixed search
   index of all documents, including distractors, for both sets. Review
   cross-group overlaps by intent and evidence. Replace leaking groups
   before locking. If separation is infeasible, expand the corpus.
3. Target 24 calibration and 24 sealed confirmation questions. In each,
   allocate four each to direct, paraphrase and multi-passage answerable
   cases, six to close unsupported cases and six to incomplete multi-fact
   requests. The latter require abstention when the whole request cannot
   be supported. This is a proposed retrieval study, separate from any
   DeepEval confirmation.
4. Two reviewers independently inspect the entire corpus, without
   retrieval scores, judge outputs or suggested labels. Capture question,
   answerability, rationale, reference answer, atomic required facts and
   alternatives of complete passage groups. Treat different groups as OR,
   passages within each as AND. For negatives, log missing information
   and tempting passages separately. Leave facts empty and evidence recall
   undefined. Record first-pass agreement, assistance and reconciled
   decisions. Unresolved items block the freeze. Owner signs off.
5. A custodian seals the confirmation file outside the development repo.
   Freeze split and corpus digests, code SHA, dependencies, encoder revision,
   chunking, ranking, K and RRF constant. Use fixed 100/20 Hybrid K=5.
   Reuse the project calibration routine only on calibration questions.
   Maximise balanced accuracy, break ties by lower false-positive rate
   then higher threshold (`abstention.calibrate_threshold`). Record all
   thresholds, counts and configuration fingerprints before unsealing.
   Keep the new artifact outside production. Any mismatch must block
   generation. Never load the old calibration as valid for this collection.
6. After explicit approval, run once offline. Compare the new cutoff
   against no cutoff and a diagnostic replay of the shipped scalar only.
   No live generation. Report false accepts / negatives, false abstentions
   / positives, balanced accuracy, admission rate, evidence recall, full
   fact coverage and unsupported admissions (including incomplete evidence
   for an answerable query). Show counts by cohort, paired disagreements
   and uncertainty. Mark empty denominators undefined. One error on either
   12-case class changes its rate by 8.3 percentage points.
7. Proposed screening rule for further study only. Require zero negative
   admissions, at least 10/12 answerable admissions with complete evidence,
   zero incomplete admissions and strictly better balanced accuracy than
   both controls. If any check fails, keep the current gate. A pass warrants
   replication on another collection before any production proposal. Never
   retune against this confirmation set or reuse it to claim independence.

The current `data/evaluation/evidence_labels_draft.json` contains placeholder
examples referencing `example_doc`. Replace them with material anchored to
real passages for a future owner review. Existing approvals of the original
25 question annotations do not approve required-fact decompositions.
