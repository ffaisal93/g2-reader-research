# Higher-ranked draft refinement: findings

The change is not consistently beneficial in this diagnostic. The checkers, thresholds and retrieved evidence were frozen. The 128 questions per model were selected without judge labels from cases where text ranked higher and refinement was triggered; both previous screening panels were excluded.

| Model | Current visual-start Avg3 | Visual start, neutral wording | Text start, same neutral wording | Text start minus current (pp) |
|---|---:|---:|---:|---:|
| q3 | 56.77 | 56.25 | 58.85 | +2.08 |
| q35 | 47.66 | 47.40 | 44.01 | -3.65 |

Qwen3 gains 2.08 points over the current editor (exploratory 95% interval −2.34 to +6.77), largely through completeness; strict correctness increases by one answer. Qwen3.5 loses 3.65 points (−7.03 to −0.52), with nine initially correct final answers lost and one recovered. These are comparisons with the existing visual-start procedure, not whole-benchmark changes.

The same-wording comparison also favors the textual start for Qwen3 and the visual start for Qwen3.5. Its exploratory intervals include zero for both models. For Qwen3.5, visual-start revisions are correct on 42/128 questions, versus 37/128 for text-start revisions. A higher ranking for an initial answer therefore does not guarantee a better subsequent revision.

The checker was trained on visual-start revisions and remains frozen here. These results evaluate the proposed change with that checker; they do not show that textual-start refinement is intrinsically inferior. No deployed procedure, checker or main-table score was changed.

Separately, the previous full 2,271-question V+T replacement has higher observed Avg3 than the original joint+text system: 61.06 versus 59.86 for Qwen3-VL-2B and 63.86 versus 62.73 for Qwen3.5-2B. Those Avg3 intervals include zero and the replacement includes checker retraining. It is an observed gain for these two models rather than an established causal benefit of the candidate change alone.

All quality labels are from the same reference-conditioned local judge. Bootstrap intervals are exploratory, do not account for shared-document dependence and are not adjusted for multiple comparisons. The balanced conditional panel is not a full-benchmark accuracy estimate.
