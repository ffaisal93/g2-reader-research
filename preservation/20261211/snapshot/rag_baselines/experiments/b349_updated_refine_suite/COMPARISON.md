# Complete comparison: fixed baselines and updated methods

Avg3 is the mean of reference-judged correctness, factuality and completeness. Every populated quality cell covers all 2,271 questions. Blank cells are pending or were not run under the stated setup; partial scores are not substituted.

| Method | Qwen3-VL-2B-Instruct | Qwen3.5-2B | Qwen3.5-4B | Gemma-4-E4B-it | Qwen3-VL-32B-Instruct |
|---|---:|---:|---:|---:|---:|
| Visual RAG (256) | 47.72 | 57.61 | 62.89 | 43.05 | 65.26 |
| Textual RAG baseline (256) | 47.17 | 43.05 | 54.79 | 51.52 | 62.35 |
| Joint draft: Q+images+text (512) | 50.68 | 57.07 | 71.38 | 59.03 | 76.54 |
| Modality fusion | 55.85 | 57.07 | 71.58 | 62.84 | 74.20 |
| DR-V | 55.60 | 60.74 | 67.43 | 43.95 | 75.22 |
| DR-VT | 57.24 | 61.05 | 71.10 | 53.05 | 77.92 |
| G²-Reader: shared Content Graph | 36.18 | 27.21 | 57.39 | 59.14 | 69.48 |
| Previous Check-and-Refine (joint+text) | 59.86 | 62.73 | 72.21 | 61.18 | 76.91 |
| Updated Check-and-Refine (visual+text) | 61.00 | 63.83 | 72.80 | 59.40 | 77.54 |
| Check-and-Refine: joint+text+visual (original Gemma recipe) |  |  |  | 62.70 |  |
| Adaptive-Refine: three-draft checker (Gemma) |  |  |  | 62.62 |  |
| Previous Adaptive-Refine | 59.87 | 62.85 | 72.21 | 64.63 | 76.78 |
| Updated six-route Adaptive-Refine | 61.00 | 63.83 | 72.80 | 59.40 | 77.54 |

The [Gemma three-draft follow-up](../b354_gemma_original_plus_visual/REPORT.md) preserves the original234 fitting questions, existing J/T/R/F answers and labels, source inputs and original training/calibration procedure, adding only the visual candidate. It is separate from the B349 visual/text retraining experiment. It uses joint-start refinement.

Gemma follow-up: restoring the previous five routes while retaining the updated checker gives **59.40 Avg3**. No fitted tree passed calibration, so it returns exactly the updated Check-and-Refine answers. This is an audited reuse of identical answers, not fresh generation. [Five-route experiment](../b350_gemma_five_route/REPORT.md).

Design provenance: the visual/text draft configuration was advanced after earlier benchmark diagnostic pilots with the two 2B Qwen models. Their full-benchmark comparisons are exploratory design comparisons. Checker parameters, refinement thresholds and route trees use public development questions only. The [earlier confirmation](../b347_visual_text_confirmation/FINDINGS.md) also reports results excluding its initial pilot questions; that study reused exact generation stages rather than measuring fresh online latency.

The shared-graph G²-Reader row uses one model-specific graph over all 1,277 documents, with online retrieval and neighbor expansion restricted to each question’s allowed documents. The [Qwen3.5-4B run](../b358_global_qwen35_4b/REPORT.md) is automated through graph construction, QA and grading; its quality cell stays blank until the full audit passes. Previous Check-and-Refine uses joint+text drafts; the updated method uses visual+text drafts and a visual-start editor.

## Exact direct candidates used by the updated method

| Method | Qwen3-VL-2B-Instruct | Qwen3.5-2B | Qwen3.5-4B | Gemma-4-E4B-it | Qwen3-VL-32B-Instruct |
|---|---:|---:|---:|---:|---:|
| Updated visual draft only (256) | 48.06 | 57.64 | 63.11 | 42.64 | 65.15 |
| Updated textual draft only (512) | 52.74 | 49.04 | 61.27 | 51.97 | 65.99 |

The updated textual draft uses its original 512-token prompt. It is not relabeled as the existing 256-token textual-RAG baseline. The visual draft uses the same 256-token procedure as visual RAG, from the new execution.

## Mean online seconds on the fixed 64-question panel

| Method | Qwen3-VL-2B-Instruct | Qwen3.5-2B | Qwen3.5-4B | Gemma-4-E4B-it | Qwen3-VL-32B-Instruct |
|---|---:|---:|---:|---:|---:|
| Visual RAG (256) | 3.18 | 4.65 | 6.16 | 3.11 | 10.33 |
| Textual RAG baseline (256) | 2.68 | 4.47 | 4.30 | 3.62 | 8.92 |
| Joint draft: Q+images+text (512) | 4.41 | 6.33 | 8.69 | 4.37 | 15.72 |
| Modality fusion | 15.22 | 38.20 | 49.48 | 41.16 | 52.75 |
| DR-V | 10.37 | 15.75 | 19.26 | 8.18 | 23.53 |
| DR-VT | 11.49 | 19.18 | 25.43 | 9.47 | 27.94 |
| Previous Check-and-Refine (joint+text) | 12.19 | 17.02 | 15.85 | 7.05 | 22.62 |
| Updated Check-and-Refine (visual+text) | 15.53 | 19.72 | 16.96 | 5.40 | 35.36 |
| Check-and-Refine: joint+text+visual (original Gemma recipe) |  |  |  |  |  |
| Adaptive-Refine: three-draft checker (Gemma) |  |  |  | 7.27 |  |
| Previous Adaptive-Refine | 11.73 | 16.98 | 15.22 | 32.81 | 22.12 |
| Updated six-route Adaptive-Refine | 15.23 | 18.99 | 17.09 | 5.38 | 34.89 |

The timing panel uses the same 64 questions per model. Updated C&R, updated adaptive and the new fusion control are independent fresh calls on the same allocations. Previous results come from B346 on separate allocations with explicit warmup. G²-Reader has no corresponding warm-panel measurement here; its full-run online means and graph-ingestion times remain in its linked report and raw results.

## Descriptive comparison with previous Adaptive-Refine

| Model | Previous Avg3 | Updated Avg3 | Difference | Independent CAL accepted a tree? | Observed quality difference |
|---|---:|---:|---:|---|---|
| Qwen3-VL-2B-Instruct | 59.87 | 61.00 | +1.13 | no | at least previous |
| Qwen3.5-2B | 62.85 | 63.83 | +0.98 | yes | at least previous |
| Qwen3.5-4B | 72.21 | 72.80 | +0.59 | no | at least previous |
| Gemma-4-E4B-it | 64.63 | 59.40 | -5.23 | no | below previous |
| Qwen3-VL-32B-Instruct | 76.78 | 77.54 | +0.76 | yes | at least previous |

Each experiment is calibrated independently; matching the previous Adaptive-Refine quality is not an acceptance requirement. The previous-quality floor was removed in the [independent calibration follow-up](../b351_independent_route_calibration/REPORT.md). All execution trees and benchmark answers remain unchanged. Calibration acceptance and benchmark comparison are reported separately: no accepted tree means the experimental candidate defaults to updated C&R, not a demonstrated benefit from learned routing. Original policies are preserved.

The raw CSV contains all three quality percentages, denominators, quality provenance and explicitly named timing scopes. Recorded full-run means have different execution histories and are not substituted for the matched-panel timing comparison.

## G²-Reader offline graph construction

| Model | Elapsed hours including queue | Allocated GPU hours |
|---|---:|---:|
| Qwen3-VL-2B-Instruct | 2.31 | 172.19 |
| Qwen3.5-2B | 4.02 | 262.27 |
| Qwen3.5-4B | 26.68 | 223.58 |
| Gemma-4-E4B-it | 3.79 | 208.67 |
| Qwen3-VL-32B-Instruct | 4.84 | 740.28 |

Each graph covers the same 1,277 documents. Elapsed time includes queueing, startup and stage barriers; allocated GPU hours also include idle and interrupted allocations. Shared PDF parsing, smoke QA and grading are excluded. These figures are separate from online answering latency.

Source reports: [fixed baselines and previous policies](../b339_complete_model_suite/REPORT.md), [matched warm timing](../b346_matched_warm_timing/REPORT.md), [model-specific shared graphs](../b341_global_model_suite/REPORT.md), [updated checker detail](REPORT.md).

## All quality metrics and timing scopes

Quality covers the full 2,271 questions whenever scores are populated. Warm means use the matched 64-question panel. Recorded full-run means retain the original run history: some legacy runs include first-request effects and G²-Reader includes online graph retrieval. These full-run means are not substituted for the matched timing comparison.

| Model | Method | Answers | Graded | Strict | Factual | Complete | Avg3 | Warm mean s (64) | Recorded full mean s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-2B-Instruct | Visual RAG (256) | 2271 | 2271 | 35.89 | 49.23 | 58.04 | 47.72 | 3.18 | 3.65 |
| Qwen3-VL-2B-Instruct | Textual RAG baseline (256) | 2271 | 2271 | 35.89 | 45.05 | 60.59 | 47.17 | 2.68 | 2.96 |
| Qwen3-VL-2B-Instruct | Joint draft: Q+images+text (512) | 2271 | 2271 | 38.88 | 47.69 | 65.48 | 50.68 | 4.41 |  |
| Qwen3-VL-2B-Instruct | Modality fusion | 2271 | 2271 | 45.18 | 56.63 | 65.74 | 55.85 | 15.22 | 15.49 |
| Qwen3-VL-2B-Instruct | DR-V | 2271 | 2271 | 43.81 | 50.46 | 72.52 | 55.60 | 10.37 | 10.40 |
| Qwen3-VL-2B-Instruct | DR-VT | 2271 | 2271 | 44.78 | 51.34 | 75.61 | 57.24 | 11.49 | 11.73 |
| Qwen3-VL-2B-Instruct | G²-Reader: shared Content Graph | 2271 | 2271 | 28.75 | 39.94 | 39.85 | 36.18 |  | 66.49 |
| Qwen3-VL-2B-Instruct | Previous Check-and-Refine (joint+text) | 2271 | 2271 | 47.73 | 55.22 | 76.62 | 59.86 | 12.19 | 15.20 |
| Qwen3-VL-2B-Instruct | Updated Check-and-Refine (visual+text) | 2271 | 2271 | 49.23 | 56.14 | 77.63 | 61.00 | 15.53 | 15.90 |
| Qwen3-VL-2B-Instruct | Check-and-Refine: joint+text+visual (original Gemma recipe) | 0 | 0 |  |  |  |  |  |  |
| Qwen3-VL-2B-Instruct | Adaptive-Refine: three-draft checker (Gemma) | 0 | 0 |  |  |  |  |  |  |
| Qwen3-VL-2B-Instruct | Previous Adaptive-Refine | 2271 | 2271 | 47.86 | 55.35 | 76.40 | 59.87 | 11.73 | 13.43 |
| Qwen3-VL-2B-Instruct | Updated six-route Adaptive-Refine | 2271 | 2271 | 49.23 | 56.14 | 77.63 | 61.00 | 15.23 | 15.90 |
| Qwen3-VL-2B-Instruct | Updated visual draft only (256) | 2271 | 2271 | 36.59 | 48.88 | 58.70 | 48.06 |  |  |
| Qwen3-VL-2B-Instruct | Updated textual draft only (512) | 2271 | 2271 | 40.25 | 46.68 | 71.29 | 52.74 |  |  |
| Qwen3.5-2B | Visual RAG (256) | 2271 | 2271 | 47.56 | 58.48 | 66.80 | 57.61 | 4.65 | 4.87 |
| Qwen3.5-2B | Textual RAG baseline (256) | 2271 | 2271 | 31.70 | 44.65 | 52.80 | 43.05 | 4.47 | 4.51 |
| Qwen3.5-2B | Joint draft: Q+images+text (512) | 2271 | 2271 | 45.75 | 53.06 | 72.39 | 57.07 | 6.33 |  |
| Qwen3.5-2B | Modality fusion | 2271 | 2271 | 48.66 | 55.61 | 66.93 | 57.07 | 38.20 | 38.69 |
| Qwen3.5-2B | DR-V | 2271 | 2271 | 49.76 | 57.02 | 75.43 | 60.74 | 15.75 | 15.24 |
| Qwen3.5-2B | DR-VT | 2271 | 2271 | 50.42 | 56.89 | 75.83 | 61.05 | 19.18 | 18.82 |
| Qwen3.5-2B | G²-Reader: shared Content Graph | 2271 | 2271 | 19.99 | 33.86 | 27.79 | 27.21 |  | 303.71 |
| Qwen3.5-2B | Previous Check-and-Refine (joint+text) | 2271 | 2271 | 51.65 | 58.04 | 78.51 | 62.73 | 17.02 | 19.46 |
| Qwen3.5-2B | Updated Check-and-Refine (visual+text) | 2271 | 2271 | 53.46 | 60.46 | 77.59 | 63.83 | 19.72 | 19.57 |
| Qwen3.5-2B | Check-and-Refine: joint+text+visual (original Gemma recipe) | 0 | 0 |  |  |  |  |  |  |
| Qwen3.5-2B | Adaptive-Refine: three-draft checker (Gemma) | 0 | 0 |  |  |  |  |  |  |
| Qwen3.5-2B | Previous Adaptive-Refine | 2271 | 2271 | 52.00 | 58.26 | 78.29 | 62.85 | 16.98 | 17.95 |
| Qwen3.5-2B | Updated six-route Adaptive-Refine | 2271 | 2271 | 53.46 | 60.46 | 77.59 | 63.83 | 18.99 | 19.57 |
| Qwen3.5-2B | Updated visual draft only (256) | 2271 | 2271 | 47.60 | 58.48 | 66.84 | 57.64 |  |  |
| Qwen3.5-2B | Updated textual draft only (512) | 2271 | 2271 | 36.20 | 42.05 | 68.87 | 49.04 |  |  |
| Qwen3.5-4B | Visual RAG (256) | 2271 | 2271 | 52.62 | 70.41 | 65.65 | 62.89 | 6.16 | 6.75 |
| Qwen3.5-4B | Textual RAG baseline (256) | 2271 | 2271 | 43.86 | 57.16 | 63.36 | 54.79 | 4.30 | 4.93 |
| Qwen3.5-4B | Joint draft: Q+images+text (512) | 2271 | 2271 | 62.40 | 68.69 | 83.05 | 71.38 | 8.69 |  |
| Qwen3.5-4B | Modality fusion | 2271 | 2271 | 64.07 | 71.07 | 79.61 | 71.58 | 49.48 | 52.27 |
| Qwen3.5-4B | DR-V | 2271 | 2271 | 58.39 | 68.43 | 75.47 | 67.43 | 19.26 | 21.56 |
| Qwen3.5-4B | DR-VT | 2271 | 2271 | 62.35 | 69.53 | 81.42 | 71.10 | 25.43 | 27.96 |
| Qwen3.5-4B | G²-Reader: shared Content Graph | 2271 | 2271 | 49.85 | 58.74 | 63.58 | 57.39 |  | 195.48 |
| Qwen3.5-4B | Previous Check-and-Refine (joint+text) | 2271 | 2271 | 63.41 | 70.28 | 82.96 | 72.21 | 15.85 | 15.85 |
| Qwen3.5-4B | Updated Check-and-Refine (visual+text) | 2271 | 2271 | 63.89 | 73.18 | 81.33 | 72.80 | 16.96 | 18.26 |
| Qwen3.5-4B | Check-and-Refine: joint+text+visual (original Gemma recipe) | 0 | 0 |  |  |  |  |  |  |
| Qwen3.5-4B | Adaptive-Refine: three-draft checker (Gemma) | 0 | 0 |  |  |  |  |  |  |
| Qwen3.5-4B | Previous Adaptive-Refine | 2271 | 2271 | 63.41 | 70.28 | 82.96 | 72.21 | 15.22 | 16.16 |
| Qwen3.5-4B | Updated six-route Adaptive-Refine | 2271 | 2271 | 63.89 | 73.18 | 81.33 | 72.80 | 17.09 | 18.26 |
| Qwen3.5-4B | Updated visual draft only (256) | 2271 | 2271 | 52.93 | 70.85 | 65.57 | 63.11 |  |  |
| Qwen3.5-4B | Updated textual draft only (512) | 2271 | 2271 | 50.20 | 59.89 | 73.71 | 61.27 |  |  |
| Gemma-4-E4B-it | Visual RAG (256) | 2271 | 2271 | 29.46 | 50.73 | 48.97 | 43.05 | 3.11 | 3.26 |
| Gemma-4-E4B-it | Textual RAG baseline (256) | 2271 | 2271 | 38.75 | 63.41 | 52.40 | 51.52 | 3.62 | 3.75 |
| Gemma-4-E4B-it | Joint draft: Q+images+text (512) | 2271 | 2271 | 47.38 | 64.69 | 65.04 | 59.03 | 4.37 |  |
| Gemma-4-E4B-it | Modality fusion | 2271 | 2271 | 52.53 | 66.75 | 69.22 | 62.84 | 41.16 | 41.44 |
| Gemma-4-E4B-it | DR-V | 2271 | 2271 | 30.43 | 52.93 | 48.48 | 43.95 | 8.18 | 7.74 |
| Gemma-4-E4B-it | DR-VT | 2271 | 2271 | 40.69 | 57.77 | 60.68 | 53.05 | 9.47 | 9.17 |
| Gemma-4-E4B-it | G²-Reader: shared Content Graph | 2271 | 2271 | 49.19 | 63.98 | 64.24 | 59.14 |  | 174.26 |
| Gemma-4-E4B-it | Previous Check-and-Refine (joint+text) | 2271 | 2271 | 50.20 | 67.55 | 65.79 | 61.18 | 7.05 | 8.20 |
| Gemma-4-E4B-it | Updated Check-and-Refine (visual+text) | 2271 | 2271 | 47.78 | 64.73 | 65.70 | 59.40 | 5.40 | 5.70 |
| Gemma-4-E4B-it | Check-and-Refine: joint+text+visual (original Gemma recipe) | 2271 | 2271 | 51.39 | 67.90 | 68.82 | 62.70 |  |  |
| Gemma-4-E4B-it | Adaptive-Refine: three-draft checker (Gemma) | 2271 | 2271 | 51.48 | 67.64 | 68.74 | 62.62 | 7.27 |  |
| Gemma-4-E4B-it | Previous Adaptive-Refine | 2271 | 2271 | 54.60 | 68.08 | 71.20 | 64.63 | 32.81 | 33.15 |
| Gemma-4-E4B-it | Updated six-route Adaptive-Refine | 2271 | 2271 | 47.78 | 64.73 | 65.70 | 59.40 | 5.38 | 5.70 |
| Gemma-4-E4B-it | Updated visual draft only (256) | 2271 | 2271 | 29.11 | 50.42 | 48.39 | 42.64 |  |  |
| Gemma-4-E4B-it | Updated textual draft only (512) | 2271 | 2271 | 39.89 | 60.63 | 55.39 | 51.97 |  |  |
| Qwen3-VL-32B-Instruct | Visual RAG (256) | 2271 | 2271 | 55.44 | 73.01 | 67.33 | 65.26 | 10.33 | 11.63 |
| Qwen3-VL-32B-Instruct | Textual RAG baseline (256) | 2271 | 2271 | 52.66 | 62.22 | 72.17 | 62.35 | 8.92 | 9.21 |
| Qwen3-VL-32B-Instruct | Joint draft: Q+images+text (512) | 2271 | 2271 | 68.60 | 74.20 | 86.83 | 76.54 | 15.72 |  |
| Qwen3-VL-32B-Instruct | Modality fusion | 2271 | 2271 | 67.64 | 74.28 | 80.67 | 74.20 | 52.75 | 54.93 |
| Qwen3-VL-32B-Instruct | DR-V | 2271 | 2271 | 66.97 | 72.26 | 86.44 | 75.22 | 23.53 | 25.18 |
| Qwen3-VL-32B-Instruct | DR-VT | 2271 | 2271 | 69.79 | 73.89 | 90.09 | 77.92 | 27.94 | 30.24 |
| Qwen3-VL-32B-Instruct | G²-Reader: shared Content Graph | 2271 | 2271 | 61.82 | 68.47 | 78.16 | 69.48 |  | 149.95 |
| Qwen3-VL-32B-Instruct | Previous Check-and-Refine (joint+text) | 2271 | 2271 | 69.09 | 74.50 | 87.14 | 76.91 | 22.62 | 22.59 |
| Qwen3-VL-32B-Instruct | Updated Check-and-Refine (visual+text) | 2271 | 2271 | 70.01 | 75.69 | 86.92 | 77.54 | 35.36 | 35.65 |
| Qwen3-VL-32B-Instruct | Check-and-Refine: joint+text+visual (original Gemma recipe) | 0 | 0 |  |  |  |  |  |  |
| Qwen3-VL-32B-Instruct | Adaptive-Refine: three-draft checker (Gemma) | 0 | 0 |  |  |  |  |  |  |
| Qwen3-VL-32B-Instruct | Previous Adaptive-Refine | 2271 | 2271 | 69.00 | 74.28 | 87.05 | 76.78 | 22.12 | 22.48 |
| Qwen3-VL-32B-Instruct | Updated six-route Adaptive-Refine | 2271 | 2271 | 70.01 | 75.69 | 86.92 | 77.54 | 34.89 | 35.65 |
| Qwen3-VL-32B-Instruct | Updated visual draft only (256) | 2271 | 2271 | 55.53 | 73.01 | 66.93 | 65.15 |  |  |
| Qwen3-VL-32B-Instruct | Updated textual draft only (512) | 2271 | 2271 | 55.88 | 64.64 | 77.45 | 65.99 |  |  |

## Original-setup reproduction for the later models

Qwen3.5-4B and Qwen3-VL-32B are being rerun with the original checker inputs, BM25@5 development policy inputs, prompts, source-checker training, five routes, GPU-stage cost measurement and calibration rules. These are separate from the earlier later-model runs above. [Reproduction progress and audit](../b357_original_matched/REPORT.md).
