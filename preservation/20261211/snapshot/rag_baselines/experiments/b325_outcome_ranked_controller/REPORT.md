# Outcome-ranked controller development result

Rejected as a general replacement. Same234 FIT /134 source-held CAL questions; cross-fitted primary ranking did not fix Qwen3 or Gemma. These are development results, not benchmark results.

| Model | Original SCOPE counts (strict/factual/complete) | Outcome-ranked incumbent | Eligible controller |
|---|---|---|---|
| q3 | [47, 58, 83] | [44, 56, 81] | None |
| q35 | [47, 56, 81] | [46, 55, 83] | [55, 64, 89] |
| gemma4_e4b | [38, 66, 69] | [39, 65, 70] | None |

Original SCOPE and strong fixed-route floors were retained. No QA weights or source-verifier weights were replaced. No fresh confirmation sources were consumed.

Next hypothesis: an exact strong-reader prefix with optional unchanged fusion/planning. This changes the computation order and avoids the current J/T-first duplication; it does not relax quality floors or use benchmark labels.
