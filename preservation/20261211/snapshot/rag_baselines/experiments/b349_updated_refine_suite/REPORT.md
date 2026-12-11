# Updated Check-and-Refine and six-route Adaptive-Refine

Phase: **complete**

Same 2,271 questions, BGE@7 question-specific text pools and five retrieved page images. Check-and-Refine uses separate visual256/text512 drafts and optional visual-start refinement. The six candidate actions are keep Check-and-Refine, visual draft only, textual draft only, fusion, DR-V and DR-VT. Original results and policies remain unchanged.

| Model | Method | Answers | Graded | Strict | Factual | Complete | Avg3 | Previous same-method Avg3 | Difference |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q3 | check_refine | 2271 | 2271 | 49.23 | 56.14 | 77.63 | 61.00 | 59.86 | +1.14 |
| q3 | adaptive_refine | 2271 | 2271 | 49.23 | 56.14 | 77.63 | 61.00 | 59.87 | +1.13 |
| q3 | visual_draft | 2271 | 2271 | 36.59 | 48.88 | 58.70 | 48.06 |  |  |
| q3 | textual_draft | 2271 | 2271 | 40.25 | 46.68 | 71.29 | 52.74 |  |  |
| q35 | check_refine | 2271 | 2271 | 53.46 | 60.46 | 77.59 | 63.83 | 62.73 | +1.10 |
| q35 | adaptive_refine | 2271 | 2271 | 53.46 | 60.46 | 77.59 | 63.83 | 62.85 | +0.98 |
| q35 | visual_draft | 2271 | 2271 | 47.60 | 58.48 | 66.84 | 57.64 |  |  |
| q35 | textual_draft | 2271 | 2271 | 36.20 | 42.05 | 68.87 | 49.04 |  |  |
| q35_4b | check_refine | 2271 | 2271 | 63.89 | 73.18 | 81.33 | 72.80 | 72.21 | +0.59 |
| q35_4b | adaptive_refine | 2271 | 2271 | 63.89 | 73.18 | 81.33 | 72.80 | 72.21 | +0.59 |
| q35_4b | visual_draft | 2271 | 2271 | 52.93 | 70.85 | 65.57 | 63.11 |  |  |
| q35_4b | textual_draft | 2271 | 2271 | 50.20 | 59.89 | 73.71 | 61.27 |  |  |
| gemma4_e4b | check_refine | 2271 | 2271 | 47.78 | 64.73 | 65.70 | 59.40 | 61.18 | -1.78 |
| gemma4_e4b | adaptive_refine | 2271 | 2271 | 47.78 | 64.73 | 65.70 | 59.40 | 64.63 | -5.23 |
| gemma4_e4b | visual_draft | 2271 | 2271 | 29.11 | 50.42 | 48.39 | 42.64 |  |  |
| gemma4_e4b | textual_draft | 2271 | 2271 | 39.89 | 60.63 | 55.39 | 51.97 |  |  |
| q3vl_32b | check_refine | 2271 | 2271 | 70.01 | 75.69 | 86.92 | 77.54 | 76.91 | +0.63 |
| q3vl_32b | adaptive_refine | 2271 | 2271 | 70.01 | 75.69 | 86.92 | 77.54 | 76.78 | +0.76 |
| q3vl_32b | visual_draft | 2271 | 2271 | 55.53 | 73.01 | 66.93 | 65.15 |  |  |
| q3vl_32b | textual_draft | 2271 | 2271 | 55.88 | 64.64 | 77.45 | 65.99 |  |  |

The previous comparison is B339: original joint+text Check-and-Refine and the original five-route Adaptive-Refine. The two 2B updated checkers are reused unchanged from B345/B347; their new measurements are fresh executions rather than reused benchmark answer strings.

If the adaptive policy executes Check-and-Refine, that actual subexecution supplies its Check-and-Refine reference answer and measured component time. If it avoids checking, a separate Check-and-Refine call is made outside the adaptive timer. Equal answers under a constant-keep policy are therefore algorithmic equivalence, not an independent routing gain.

Visual/text draft rows use the exact initial candidate calls (256/512 tokens). The original textual-RAG baseline uses a different 256-token instruction and is not relabeled. No benchmark labels fit checkers, thresholds or trees. Negative results are retained.

## Warm timing panel

Same 64 fixed questions as B346. New methods are independent fresh calls on the same allocation; the previous Adaptive-Refine timings come from the earlier matched-question B346 allocation. These are separate allocations, not simultaneous old/new same-host measurements.

| Model | Method | N | Mean seconds |
|---|---|---:|---:|
| q3 | check_refine | 64 | 15.531 |
| q3 | adaptive_refine | 64 | 15.235 |
| q3 | fusion | 64 | 15.223 |
| q3 | previous_adaptive | 64 | 11.735 |
| q35 | check_refine | 64 | 19.717 |
| q35 | adaptive_refine | 64 | 18.986 |
| q35 | fusion | 64 | 38.203 |
| q35 | previous_adaptive | 64 | 16.985 |
| q35_4b | check_refine | 64 | 16.961 |
| q35_4b | adaptive_refine | 64 | 17.088 |
| q35_4b | fusion | 64 | 49.478 |
| q35_4b | previous_adaptive | 64 | 15.221 |
| gemma4_e4b | check_refine | 64 | 5.396 |
| gemma4_e4b | adaptive_refine | 64 | 5.376 |
| gemma4_e4b | fusion | 64 | 41.161 |
| gemma4_e4b | previous_adaptive | 64 | 32.813 |
| q3vl_32b | check_refine | 64 | 35.361 |
| q3vl_32b | adaptive_refine | 64 | 34.894 |
| q3vl_32b | fusion | 64 | 52.748 |
| q3vl_32b | previous_adaptive | 64 | 22.116 |
