# Gemma three-draft Check-and-Refine

The original Gemma checker training data, old J/T/R/F answers and labels, source prefixes, training hyperparameters, readout fitting and calibration rules were preserved. Q+V is the only added training and initial-answer candidate. The checker was retrained on all 234 original fitting questions. Refinement remains joint-start. The DATA_AUDIT.json records preservation checks.

| Method | N | Strict | Factual | Complete | Avg3 |
|---|---:|---:|---:|---:|---:|
| three_draft_check_refine | 2271 | 51.39 | 67.90 | 68.82 | 62.70 |
| fixed_two_drafts | 2271 | 48.04 | 65.57 | 65.65 | 59.75 |
| fixed_three_drafts | 2271 | 51.30 | 67.72 | 68.91 | 62.64 |

Final selections: {'text': 773, 'joint': 1101, 'visual': 382, 'refined': 15}. Refinements: 53.

This is an exploratory follow-up motivated by earlier benchmark diagnostics. No test labels select the threshold.
