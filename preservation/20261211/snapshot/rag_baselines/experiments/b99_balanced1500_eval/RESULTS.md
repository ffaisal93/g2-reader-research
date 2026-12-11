# Balanced 1,500 held-out evaluation

Taxonomy router frozen from the separate 1,500-example training split. Selected method: `derived_from_predicted_taxonomy`.

| Family | System | B82 routes | EM | Word F1 | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-2B | Base model | 0 | 4.60% | 27.54% | 42.80% (642) | 53.93% (809) | 66.27% (994) |
| Qwen3-2B | B47 | 0 | 21.40% | 55.24% | 45.27% (679) | 50.13% (752) | 79.00% (1185) |
| Qwen3-2B | Prompt-only B82 | 1500 | 16.07% | 36.68% | 41.80% (627) | 55.53% (833) | 59.40% (891) |
| Qwen3-2B | Trained B82 | 1500 | 22.87% | 54.97% | 48.73% (731) | 55.40% (831) | 76.07% (1141) |
| Qwen3-2B | Trained B82 + B98 selector | 95 | 22.20% | 55.94% | 46.67% (700) | 51.60% (774) | 79.20% (1188) |
| Qwen3-2B | Trained B82 + new taxonomy router | 750 | 22.73% | 55.94% | 48.33% (725) | 53.73% (806) | 79.07% (1186) |
| Qwen3-2B | **B101 learned B47/B82 answer selector** | **1425** | — | — | **50.67% (760)** | **56.93% (854)** | **78.13% (1172)** |
| Qwen3.5-2B | Base model | 0 | 0.60% | 24.17% | 57.53% (863) | 67.27% (1009) | 77.20% (1158) |
| Qwen3.5-2B | B47 | 0 | 7.80% | 37.93% | 54.00% (810) | 61.33% (920) | 80.00% (1200) |
| Qwen3.5-2B | Prompt-only B82 | 1500 | 22.80% | 39.52% | 42.93% (644) | 61.27% (919) | 52.73% (791) |
| Qwen3.5-2B | Trained B82 | 1500 | 20.07% | 51.09% | 55.53% (833) | 66.73% (1001) | 74.60% (1119) |
| Qwen3.5-2B | Trained B82 + B98 selector | 1415 | 17.80% | 48.98% | 56.27% (844) | 67.27% (1009) | 75.53% (1133) |
| Qwen3.5-2B | Trained B82 + new taxonomy router | 773 | 11.73% | 42.01% | 54.13% (812) | 64.80% (972) | 75.93% (1139) |
| Qwen3.5-2B | **B100 learned base/B82 answer selector** | **388** | — | — | **63.13% (947)** | **70.27% (1054)** | **82.40% (1236)** |

## B100 base/B82 selector

B100 uses only the separate balanced training split for teacher labels and a document-grouped 302-question validation split for threshold calibration. It never uses official evaluation outcomes for fitting or calibration. The selector routes 388 evaluation questions to trained B82 and keeps the base answer for 1,112. Relative to base, it recovers 97 strict failures and damages 13 strict successes, for a net gain of 84 correct answers (**+5.60 points**). It reaches **63.13% strict**, compared with 57.53% for base, 55.53% for B82, and a 69.60% base/B82 oracle ceiling.

## B101 B47/B82 selector

B101 applies the same training-only, document-grouped selector method to Qwen3-2B, choosing between B47 and trained B82. It routes 1,425 evaluation questions to B82 and 75 to B47. It reaches **50.67% strict**, compared with 45.27% for B47, 48.73% for trained B82, and a 55.53% B47/B82 oracle ceiling. Thus it adds **29 strict answers (+1.93 points)** over the stronger individual candidate without using evaluation labels for fitting or calibration.

## Taxonomy classifier held-out accuracy

| Head | Accuracy |
|---|---:|
| planning_structure | 63.47% |
| answer_cardinality | 84.73% |
| terminal_operation | 61.87% |
| question_form | 94.33% |

<!-- B82_STRATIFIED_BEGIN -->
## Results for the categories where planning helps most

For each model family and evaluation set, taxonomy labels are ranked by the strict-correctness gain of **trained B82 over the matching base model**. The **planning-benefit** subset is the union of the top two positive labels; **all other** is its exact complement. This is a descriptive slice of the evaluated outcomes, not a deployable routing rule. Each result table is independently sorted in ascending order of strict correctness. All metrics reuse the frozen per-question Qwen3.5-27B judgments.

## New balanced 1,500-question evaluation

### Qwen3-2B

Top planning-benefit labels: `planning_structure=bridge` (n=375, B82−base +13.33 points); `terminal_operation=comparison_selection` (n=214, B82−base +12.62 points).

### Qwen3-2B — top planning-benefit categories

Subset size: **464 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Base model | 45.04% (209) | 57.54% (267) | 68.97% (320) |
| 2 | Prompt-only B82 | 53.45% (248) | 61.85% (287) | 75.43% (350) |
| 3 | B47 | 55.17% (256) | 58.19% (270) | 87.50% (406) |
| 4 | Trained B82 | 57.76% (268) | 64.01% (297) | 83.62% (388) |

### Qwen3-2B — all other questions

Subset size: **1,036 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Prompt-only B82 | 36.58% (379) | 52.70% (546) | 52.22% (541) |
| 2 | B47 | 40.83% (423) | 46.53% (482) | 75.19% (779) |
| 3 | Base model | 41.80% (433) | 52.32% (542) | 65.06% (674) |
| 4 | Trained B82 | 44.69% (463) | 51.54% (534) | 72.68% (753) |

### Qwen3.5-2B

Top planning-benefit labels: `terminal_operation=retrieval` (n=214, B82−base +7.01 points); `terminal_operation=verification` (n=214, B82−base +4.21 points).

### Qwen3.5-2B — top planning-benefit categories

Subset size: **428 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Base model | 74.30% (318) | 80.37% (344) | 92.29% (395) |
| 2 | Prompt-only B82 | 75.47% (323) | 80.37% (344) | 86.92% (372) |
| 3 | B47 (optimized) | 76.17% (326) | 79.91% (342) | 94.63% (405) |
| 4 | Trained B82 | 79.91% (342) | 83.41% (357) | 93.22% (399) |

### Qwen3.5-2B — all other questions

Subset size: **1,072 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Prompt-only B82 | 29.94% (321) | 53.64% (575) | 39.09% (419) |
| 2 | B47 (optimized) | 45.15% (484) | 53.92% (578) | 74.16% (795) |
| 3 | Trained B82 | 45.80% (491) | 60.07% (644) | 67.16% (720) |
| 4 | Base model | 50.84% (545) | 62.03% (665) | 71.18% (763) |


## Old 1,514-question evaluation

### Qwen3-2B

Top planning-benefit labels: `terminal_operation=comparison_selection` (n=356, B82−base +14.04 points); `planning_structure=compositional` (n=229, B82−base +6.55 points).

### Qwen3-2B — top planning-benefit categories

Subset size: **543 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Base model | 31.86% (173) | 43.65% (237) | 57.27% (311) |
| 2 | Prompt-only B82 | 38.67% (210) | 46.22% (251) | 60.41% (328) |
| 3 | Trained B82 | 42.36% (230) | 48.62% (264) | 73.85% (401) |
| 4 | B47 | 45.30% (246) | 50.83% (276) | 79.01% (429) |

### Qwen3-2B — all other questions

Subset size: **971 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Base model | 39.13% (380) | 47.06% (457) | 62.41% (606) |
| 2 | Trained B82 | 39.86% (387) | 51.49% (500) | 62.82% (610) |
| 3 | Prompt-only B82 | 43.05% (418) | 52.21% (507) | 62.31% (605) |
| 4 | B47 | 43.36% (421) | 53.76% (522) | 68.28% (663) |

### Qwen3.5-2B

Top planning-benefit labels: `terminal_operation=verification` (n=65, B82−base +23.08 points); `terminal_operation=comparison_selection` (n=356, B82−base +20.22 points).

### Qwen3.5-2B — top planning-benefit categories

Subset size: **421 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Base model | 42.99% (181) | 51.31% (216) | 66.51% (280) |
| 2 | Prompt-only B82 | 49.41% (208) | 55.11% (232) | 61.28% (258) |
| 3 | B47 (optimized) | 52.97% (223) | 55.82% (235) | 81.24% (342) |
| 4 | Trained B82 | 63.66% (268) | 67.22% (283) | 81.95% (345) |

### Qwen3.5-2B — all other questions

Subset size: **1,093 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Prompt-only B82 | 39.07% (427) | 53.16% (581) | 47.39% (518) |
| 2 | Base model | 39.25% (429) | 49.41% (540) | 56.91% (622) |
| 3 | B47 (optimized) | 43.82% (479) | 51.05% (558) | 71.82% (785) |
| 4 | Trained B82 | 45.56% (498) | 55.63% (608) | 68.71% (751) |
<!-- B82_STRATIFIED_END -->
