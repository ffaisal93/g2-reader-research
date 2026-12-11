# Gemma three-draft Check-and-Refine — running

Initial candidates: joint (question + images + text), visual (question + images) and textual (question + text). All three are scored by the frozen updated B349 checker. The checker weights are unchanged; this isolates adding the joint candidate. The refinement threshold is recalibrated on the 134 public calibration questions. Visual-start DR-V supplies conditional refinement. The final answer is the highest-ranked initial draft or revision.

The Slurm dependency chain is submitted through grading and reporting:

| Stage | Job | Scope |
|---|---:|---|
| Public development scoring | 6085529 | 134 calibration questions, 8 GPUs |
| Threshold calibration | 6085530 | CPU, no benchmark labels |
| End-to-end smoke | 6085531 | 8 questions, 8 GPUs |
| Full answering | 6085532 | 2,271 questions, 16 nodes / 128 GPUs |
| Offline grading | 6085533 | Same frozen local judge, 2 nodes |
| Final report | 6085534 | CPU |

Full answering starts only after the smoke test succeeds. Existing results remain unchanged. Development scoring is complete (134/134) and checker-score parity passed. Calibration selected a zero refinement threshold, so this frozen-checker variant selects among the three drafts without refinement. The end-to-end smoke test is running. No benchmark answer-quality result is available yet. The final report replaces this progress file when grading completes.

This is an exploratory follow-up motivated by earlier benchmark diagnostics. It does not retrain the checker to include joint candidates. Source-score parity is checked against the existing saved public-development features before threshold calibration.

Superseded by [joint-start refinement](../b353_gemma_three_joint_refine/REPORT.md) at the user's request. Pending full evaluation and grading jobs were cancelled; completed development and smoke records remain intact.
