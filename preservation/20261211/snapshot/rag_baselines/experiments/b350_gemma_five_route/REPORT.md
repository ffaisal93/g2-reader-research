# Gemma: previous five routes with the updated source checker

The five actions are keep updated Check-and-Refine, structured visual answering, modality fusion, DR-V and DR-VT. The source checker, its visual/text drafts and refinement threshold are unchanged from B349. The route tree is refitted on the same 234 public FIT questions and selected on the same 134 CAL questions. All original quality/cost acceptance requirements remain in force. Benchmark scores do not fit the tree.

No candidate passed every calibration requirement. The frozen policy therefore always keeps updated Check-and-Refine. This gives exactly the same answers on all 2,271 benchmark questions; the completed B349 outputs and labels are reused with an answer-by-answer equivalence audit. This is not a fresh generation or timing run.

| Gemma method | Avg3 |
|---|---:|
| Previous Check-and-Refine | 61.18 |
| Previous Adaptive-Refine | 64.63 |
| Updated Check-and-Refine | 59.40 |
| Previous five routes + updated checker | 59.40 |

Restoring the five-route action set alone does not restore the previous Gemma result. This experiment retains the updated visual/text draft pair; it does not restore the previous joint/text pair.
