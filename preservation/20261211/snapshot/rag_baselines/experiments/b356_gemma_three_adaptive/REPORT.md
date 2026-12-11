# Gemma Adaptive-Refine using three-draft Check-and-Refine

The frozen B354 source checker and joint-start refinement are unchanged. The previous five-route action set and public B324234 FIT/134 CAL policy data are used. Calibration does not require matching older Adaptive-Refine.

| Method | Avg3 | Mean online seconds (64) |
|---|---:|---:|
| Three-draft Check-and-Refine | 62.70 | 7.26 |
| New Adaptive-Refine | 62.62 | 7.27 |
| Previous Adaptive-Refine | 64.63 | |

Final route counts: {'keep': 2271}. Tree: {"action": 0, "count": 234}.

Quality covers all2,271 questions with the unchanged reference-conditioned local judge. Timing comes from independent actual calls on the same64-question panel. The generation-only development cost proxy excludes checker overhead; actual online timing includes it. This is an exploratory follow-up, not a fresh untouched test set.
