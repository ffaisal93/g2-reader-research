# Existing-score diagnostic: visual versus textual drafts

No model calls or new labels. Candidate answers are matched to existing judgments by question/answer key and exact rubric, question, reference and candidate prompt hash. Empty answers count as failures.

| Model | Paired labels / 2,271 | Visual strict | Text strict | Higher-ranked draft strict | Best-of-two strict | One correct: checker picks it |
|---|---:|---:|---:|---:|---:|---:|
| q3 | 1545 | 36.50 | 49.39 | 51.65 | 58.51 | 77.96% (375/481) |
| q35 | 1354 | 44.31 | 47.05 | 50.89 | 60.93 | 67.07% (277/413) |

Strict correctness uses the existing reference-conditioned judge. All methods in a row use the same paired-label subset. Missing labels are not failures. Coverage is incomplete and favors text-selected cases, so these comparisons are subject to selection bias.

| Model | Only one draft correct | Always pick text | Checker picks correct draft | Rank-margin / quality-difference Spearman correlation |
|---|---:|---:|---:|---:|
| q3 | 481 | 70.69% | 77.96% | 0.343 |
| q35 | 413 | 54.48% | 67.07% | 0.326 |

The rank margin is visual ranking score minus textual ranking score. The quality difference is the sum of the visual draft’s three judge labels minus the textual draft’s corresponding sum. Positive association means the checker tends to favor the better draft.

| Model | Text selected and refinement runs | Initially correct, finally wrong | Initially wrong, finally correct | Text alone correct: still correct after final selection |
|---|---:|---:|---:|---:|
| q3 | 1007 | 16 | 20 | 242/255 |
| q35 | 542 | 8 | 14 | 91/99 |

The final selection can retain the textual draft; the refined answer does not automatically replace it. The observed losses therefore reflect the existing refinement-plus-selection procedure. A text-anchored refinement has not been generated or evaluated. These statistics support testing that alternative but cannot predict its accuracy.

Cross-question ranking-score correlations in the JSON are descriptive because ranking was trained within each question. No thresholds, checkers or policies were refitted from this analysis.
