# Full V+T confirmation: paired findings

Avg3 is the mean of the frozen local judge’s correctness, factuality and completeness labels. The independent cohort excludes both 64-question screening panels. Neither checker was refitted after screening.

| Model | Cohort | Questions | Original J+T Avg3 | New V+T Avg3 | Difference (pp) | Exploratory 95% interval | Wins / losses / ties |
|---|---|---:|---:|---:|---:|---|---|
| q3 | full | 2271 | 59.86 | 61.06 | +1.20 | [-0.06, +2.50] | 278 / 242 / 1751 |
| q3 | independent_confirmation | 2143 | 59.76 | 60.80 | +1.04 | [-0.23, +2.33] | 261 / 232 / 1650 |
| q35 | full | 2271 | 62.73 | 63.86 | +1.13 | [-0.23, +2.55] | 329 / 295 / 1647 |
| q35 | independent_confirmation | 2143 | 62.79 | 63.76 | +0.96 | [-0.48, +2.41] | 307 / 278 / 1558 |

| Model | Subset | Questions | Original Avg3 | V+T Avg3 | Difference (pp) |
|---|---|---:|---:|---:|---:|
| q3 | feta_tab | 350 | 66.86 | 66.76 | -0.10 |
| q3 | paper_tab | 377 | 48.98 | 48.81 | -0.18 |
| q3 | scigraphqa | 407 | 53.64 | 53.15 | -0.49 |
| q3 | slidevqa | 551 | 63.58 | 65.21 | +1.63 |
| q3 | spiqa | 586 | 63.48 | 67.12 | +3.64 |
| q35 | feta_tab | 350 | 70.86 | 69.05 | -1.81 |
| q35 | paper_tab | 377 | 54.20 | 53.93 | -0.27 |
| q35 | scigraphqa | 407 | 52.50 | 55.04 | +2.54 |
| q35 | slidevqa | 551 | 68.30 | 70.11 | +1.81 |
| q35 | spiqa | 586 | 65.24 | 67.41 | +2.16 |

Intervals resample questions within each subset (10,000 replicates, seed 344). They are exploratory, do not account for shared-document dependence and are not adjusted for multiple comparisons. Wins and losses compare the sum of three judge labels per question.

The full comparison changes both candidate design and checker fitting. It therefore evaluates the complete replacement, rather than isolating the causal contribution of V+T drafts. The matched retrained J+T control is available on the second 64-question panel. Exact recorded generation stages are reused, so this run supports quality comparisons and does not supply new online latency measurements.
