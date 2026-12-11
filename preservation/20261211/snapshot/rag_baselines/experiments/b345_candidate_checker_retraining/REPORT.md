# Retrained Check-and-Refine candidate ablations

Phase: **complete**

Each design has its own verification-only LoRA, three quality readouts, ranking head and development-calibrated threshold. The 234 FIT and 134 CAL questions are public development data, separate from the benchmark. Visual-only checks use images only; the other checks use images and text.

This is a second balanced 64-question panel, excluding the frozen-checker pilot IDs. Question-level separation does not imply document-disjoint panels. Recorded generation reuse accelerates the diagnostic; timings are cost proxies rather than fresh online latency.

Checker sources are the initial retrieved bundle. The visual-text refinement variant can retrieve additional Search-query text, but those new chunks are not added to the cached checker prefix. This limits what that checker can verify.

| Model | Variant | Answers | Strict | Factual | Complete | Avg3 | Delta vs original current | Delta vs retrained current |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| q3 | current_jt | 64 | 46.88 | 50.00 | 73.44 | 56.77 | -1.04 | +0.00 |
| q3 | joint_only | 64 | 46.88 | 48.44 | 71.88 | 55.73 | -2.08 | -1.04 |
| q3 | visual_only | 64 | 53.12 | 59.38 | 76.56 | 63.02 | +5.21 | +6.25 |
| q3 | visual_text_refinement | 64 | 50.00 | 59.38 | 76.56 | 61.98 | +4.17 | +5.21 |
| q3 | visual_text_pair | 64 | 51.56 | 60.94 | 76.56 | 63.02 | +5.21 | +6.25 |
| q3 | three_drafts | 64 | 50.00 | 51.56 | 73.44 | 58.33 | +0.52 | +1.56 |
| q35 | current_jt | 64 | 56.25 | 59.38 | 78.12 | 64.58 | -0.52 | +0.00 |
| q35 | joint_only | 64 | 53.12 | 56.25 | 78.12 | 62.50 | -2.60 | -2.08 |
| q35 | visual_only | 64 | 54.69 | 57.81 | 75.00 | 62.50 | -2.60 | -2.08 |
| q35 | visual_text_refinement | 64 | 57.81 | 60.94 | 78.12 | 65.62 | +0.52 | +1.04 |
| q35 | visual_text_pair | 64 | 57.81 | 62.50 | 79.69 | 66.67 | +1.56 | +2.08 |
| q35 | three_drafts | 64 | 64.06 | 67.19 | 81.25 | 70.83 | +5.73 | +6.25 |

All diagnostic examples and outcomes are preserved; no threshold is fit on these benchmark labels. A positive difference on 64 questions is a screening signal, not a claim of full-benchmark superiority. The JSON contains paired wins/losses and exploratory bootstrap intervals, without adjustment for multiple comparisons.

Original current: deployed frozen J+T checker. Retrained current: J+T with the same new training/calibration procedure as the ablations. These separate architectural effects from changes in checker fitting. Calibration chooses either base or adapted source features before evaluation.
