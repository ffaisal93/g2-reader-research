# Frozen V+T Check-and-Refine: full confirmation

Phase: **complete**

The V+T candidate design and its two checkers are unchanged from the retrained pilot. Existing exact generation stages are reused; missing visual revisions use the same frozen generator. This evaluates answer quality and does not measure fresh online latency.

| Model | Cohort | N | Strict | Factual | Complete | Avg3 | Original J+T Avg3 | Difference |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| q3 | full | 2271 | 49.58 | 56.45 | 77.15 | 61.06 | 59.86 | 1.20 |
| q3 | independent_confirmation | 2143 | 49.23 | 56.04 | 77.13 | 60.80 | 59.76 | 1.04 |
| q35 | full | 2271 | 53.50 | 60.50 | 77.59 | 63.86 | 62.73 | 1.13 |
| q35 | independent_confirmation | 2143 | 53.29 | 60.29 | 77.69 | 63.76 | 62.79 | 0.96 |

The independent confirmation excludes all 128 questions from both earlier pilots. Public development data alone supplied training and thresholds. The full comparison is against the deployed original J+T checker; the matched retrained J+T control is reported in the 64-question pilot. Candidate design and checker retraining are therefore not isolated by the full comparison.
