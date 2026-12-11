# Full-benchmark checker diagnostics

These measurements use the same 2,271 questions and the frozen reference-based judge. They describe observed choices, not verified source faithfulness. No checker, threshold or route policy is fitted using these outcomes.

| Model | Initial visual / text | Refinement % | Final visual / text / revised | Route actions |
|---|---|---:|---|---|
| Qwen3-VL-2B-Instruct | 841 / 1430 | 81.86 | 533 / 1079 / 659 | keep: 2271 |
| Qwen3.5-2B | 1077 / 1194 | 63.28 | 770 / 968 / 533 | keep: 2271 |
| Qwen3.5-4B | 987 / 1284 | 31.79 | 845 / 1155 / 271 | keep: 2271 |
| Gemma-4-E4B-it | 824 / 1447 | 0.00 | 824 / 1447 / 0 | keep: 2271 |
| Qwen3-VL-32B-Instruct | 1078 / 1193 | 69.57 | 741 / 954 / 576 | keep: 2271 |

## Frozen checker configuration

| Model | Usable source-supervision fitting questions | Verification features | Refinement threshold |
|---|---:|---|---:|
| Qwen3-VL-2B-Instruct | 225 | adapted | 0.9898110100325819 |
| Qwen3.5-2B | 220 | frozen | 0.9870522814610124 |
| Qwen3.5-4B | 223 | frozen | 0.9601757938391471 |
| Gemma-4-E4B-it | 217 | frozen | 0.0 |
| Qwen3-VL-32B-Instruct | 229 | adapted | 0.9999999983118852 |

The public fitting pool contains 234 questions. Source-supervision counts exclude questions without usable source-teacher labels. Calibration selects either adapter-modified verification features or frozen-base features; both options use trained quality and ranking readouts. Frozen-base features do not activate the verification adapter online. A zero threshold disables refinement.

## Selection quality and changes after refinement

Quality cells are populated only after all visual drafts, textual drafts and delivered answers for a model are graded. Ranking accuracy uses only questions where exactly one initial draft is judged correct; both fixed-choice comparators use that same subset. Recovered/lost counts compare the initially selected draft with the final delivered answer.

| Model | One-correct cases | Checker % | Always visual % | Always text % | Initial Avg3 | Delivered Avg3 | Strict recovered / lost |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-VL-2B-Instruct | 707 | 75.95 | 44.13 | 55.87 | 58.70 | 61.00 | 104 / 42 |
| Qwen3.5-2B | 799 | 76.47 | 66.21 | 33.79 | 61.82 | 63.83 | 80 / 29 |
| Qwen3.5-4B | 770 | 78.57 | 54.03 | 45.97 | 70.50 | 72.80 | 72 / 12 |
| Gemma-4-E4B-it | 847 | 85.60 | 35.54 | 64.46 | 59.40 | 59.40 | 0 / 0 |
| Qwen3-VL-32B-Instruct | 714 | 85.15 | 49.44 | 50.56 | 75.05 | 77.54 | 94 / 20 |
