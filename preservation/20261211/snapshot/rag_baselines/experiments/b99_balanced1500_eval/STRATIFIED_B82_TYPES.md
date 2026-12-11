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
