# Independent route-policy calibration

The previous Adaptive-Refine quality floor is removed. Each experiment is calibrated independently. The remaining quality/cost requirements are unchanged. Original policies and results remain preserved.

Candidate trees, feature cutoffs, checker weights and refinement thresholds are unchanged: the removed requirement affected only final calibration acceptance. No model fitting or generation needs repeating when the newly selected execution tree is exactly the same.

| Experiment | Previous accepted index | Independent accepted index | Execution changed? | Avg3 |
|---|---:|---:|---|---:|
| q3 | None | None | no | 61.00 |
| q35 | None | 0 | no | 63.83 |
| q35_4b | None | None | no | 72.80 |
| gemma4_e4b | None | None | no | 59.40 |
| q3vl_32b | 1 | 1 | no | 77.54 |
| gemma_previous_five_routes | None | None | no | 59.40 |

Gemma: neither the five-route nor six-route fit passes all remaining requirements. Both still fall back to updated Check-and-Refine. Qwen3.5-2B now accepts a constant-keep tree instead of invoking fallback; its executed procedure and answers are unchanged.

These are independent experimental results. Comparisons with previous methods are descriptive and do not control whether the new policy is accepted.
