# Cached KEEP/EDIT solver pilot: negative development result

The one-epoch correction role did not preserve answer quality on the source-group check half. Do not deploy it or add it as a successful benchmark row. Model/policy selection used only the selection half; these are repeatedly used development data, not an untouched final test.

| Reader | Selection-chosen mode | Cases | Unchanged draft: strict / factual / complete | Conditional role: strict / factual / complete |
|---|---|---:|---:|---:|
| Qwen3-VL-2B | Public | 64 | 18.75 / 26.56 / 42.19% | 15.63 / 23.44 / 37.50% |
| Qwen3.5-2B | Trained | 64 | 26.56 / 37.50 / 40.63% | 20.31 / 37.50 / 35.94% |

The correction continuations themselves also fail to reliably improve answers. This is not a threshold-only problem. A larger serving-cost run was withheld because neither reader passed the quality gate. No teacher source audit was required for a qualified policy, because there were no qualified policies; the zero-case audit is not evidence of source correctness.

Technical execution checks did pass on four FIT cases per reader: KEEP returns the exact draft without decoding a correction; conditional EDIT matches the offline forced-EDIT raw text and decision probability exactly. These eight checks establish mechanics only. Their timings are not full-pipeline cost measurements.

All targets used both source and reference-based verification. Source/reference teachers remain imperfect and are not human gold. The input text audit found the supplied natural FIT draft string equal to the original raw base output on 127/127 Qwen3 and 128/128 Qwen3.5 cases; teacher-forced cache numerics are still not guaranteed identical to autoregressive inference. Calibration used actual greedy caches and byte-checked drafts.

Next diagnostic: improve grounded training coverage and separate source adequacy from the actual value of the unchanged refinement solver. Do not treat a correct peer answer as proof that a new correction role can generate it.

Artifacts: `POLICY_RESULTS.json`, `DATA_AUDIT.json`, `FIT_PREFIX_TEXT_AUDIT.json`, `serving_smoke/`, and scheduling/selection amendments. The main 2,271-question result tables remain unchanged.
