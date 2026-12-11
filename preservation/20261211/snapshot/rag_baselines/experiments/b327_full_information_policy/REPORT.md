# Full-feedback policy-tree development result

Same observed SCOPE states, actual optional routes and quality floors as B324. Tree depth selected by target-source-group FIT cross-validation. CAL remains reused development; no benchmark outcomes entered fitting.

| Model | SCOPE strict/factual/complete | Selected counts | Selected Avg3 | Status |
|---|---|---|---:|---|
| q3 | [47, 58, 83] | Unchanged reference | — | No new CAL promotion; FIT CV chose keep |
| q35 | [47, 56, 81] | [58, 64, 86] | 51.74% | New branch passes CAL |
| gemma4_e4b | [38, 66, 69] | [52, 74, 80] | 51.24% | New branch passes CAL |

Learned rules (FIT only):

- Qwen3: constant KEEP; no validated benefit from another branch.
- Qwen3.5: when the first text chunk matching any provided visual document is ranked1–2, KEEP; otherwise request the structured visual reader. An empty fallback returns SCOPE. This uses supplied retrieval metadata, never the gold target document.
- Gemma: selected SCOPE source-ranking score at most0.2010834947108993 requests full fusion; larger scores KEEP. This is an arbitrary-unit learned ranking score, not a20% probability.

Gemma selected counts52/74/80 exceed fixed fusion50/71/77 on all3 development metrics. Qwen3.5 reaches58/64/86. These are134-question CAL counts, not full-benchmark results.

Work savings are only generation-stage estimates here. Actual cache/verification-inclusive serving cost and source-held confirmation are required. The unchanged Qwen3 reference is not misreported as a new CAL success.

B328 freezes the common conservative promotion procedure: use a newly eligible policy, otherwise retain the original reference. It compiles each learned predicate at its earliest available observation without changing the output policy; technical output parity is required.
