# Full VisDoMBench evaluation (2,271 questions)

Official visual retrieval: ColQwen2-v0.1, top five pages. `Word F1` uses the project's multi-reference normalization for continuity with prior tables; `Official literal F1` exactly reproduces VisDoM's released `eval.py`. The frozen Qwen3.5-27B rubric additionally reports strict correctness, factual correctness, and completeness.

## Complete 2,271-question benchmark

| Family | System | EM | Word F1 | Official literal F1 | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-2B | Base | 2.77% (63) | 24.50% | 23.48% | 36.50% (829) | 47.51% (1079) | 59.05% (1341) |
| Qwen3-2B | Prompt-only B82 | 12.15% (276) | 35.25% | 32.63% | 39.28% (892) | 51.74% (1175) | 56.36% (1280) |
| Qwen3-2B | B47 | 13.69% (311) | 40.22% | 37.52% | 40.60% (922) | 55.66% (1264) | 62.57% (1421) |
| Qwen3-2B | Trained B82 | 12.42% (282) | 37.20% | 34.76% | 37.25% (846) | 52.97% (1203) | 57.64% (1309) |
| Qwen3-2B | B98 B47/B82 selector | 13.87% (315) | 40.37% | 37.64% | 40.69% (924) | 55.92% (1270) | 62.26% (1414) |
| Qwen3.5-2B | Base | 1.32% (30) | 21.87% | 21.33% | 41.08% (933) | 52.18% (1185) | 60.28% (1369) |
| Qwen3.5-2B | Prompt-only B82 | 14.13% (321) | 29.60% | 27.11% | 36.20% (822) | 53.72% (1220) | 43.33% (984) |
| Qwen3.5-2B | B47 | 9.34% (212) | 34.56% | 32.74% | 44.65% (1014) | 54.12% (1229) | 69.18% (1571) |
| Qwen3.5-2B | Trained B82 | 14.22% (323) | 40.56% | 37.48% | 46.85% (1064) | 59.27% (1346) | 65.39% (1485) |
| Qwen3.5-2B | B98 B47/B82 selector | 14.13% (321) | 40.63% | 37.53% | 47.16% (1071) | 59.45% (1350) | 65.83% (1495) |

## Newly evaluated FeTaTab + SciGraphQA subset (757)

| Family | System | EM | Word F1 | Official literal F1 | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-2B | Base | 0.13% (1) | 35.48% | 35.05% | 36.46% (276) | 50.86% (385) | 56.01% (424) |
| Qwen3-2B | Prompt-only B82 | 0.26% (2) | 31.80% | 31.37% | 34.87% (264) | 55.09% (417) | 45.84% (347) |
| Qwen3-2B | B47 | 0.00% (0) | 32.61% | 32.05% | 33.69% (255) | 61.56% (466) | 43.46% (329) |
| Qwen3-2B | Trained B82 | 0.13% (1) | 30.45% | 29.78% | 30.25% (229) | 57.99% (439) | 39.37% (298) |
| Qwen3-2B | B98 B47/B82 selector | 0.00% (0) | 32.62% | 32.04% | 33.55% (254) | 61.69% (467) | 43.33% (328) |
| Qwen3.5-2B | Base | 0.00% (0) | 33.03% | 32.98% | 42.67% (323) | 56.67% (429) | 61.69% (467) |
| Qwen3.5-2B | Prompt-only B82 | 0.00% (0) | 16.40% | 16.25% | 24.70% (187) | 53.76% (407) | 27.48% (208) |
| Qwen3.5-2B | B47 | 0.26% (2) | 37.50% | 37.21% | 41.22% (312) | 57.60% (436) | 58.65% (444) |
| Qwen3.5-2B | Trained B82 | 0.13% (1) | 32.82% | 32.18% | 39.37% (298) | 60.11% (455) | 51.39% (389) |
| Qwen3.5-2B | B98 B47/B82 selector | 0.13% (1) | 33.00% | 32.36% | 39.63% (300) | 60.24% (456) | 51.78% (392) |

## B98 routing on the new 757 questions

| Family | B82 | B47 | Frozen threshold |
|---|---:|---:|---:|
| Qwen3-2B | 45 | 712 | 0.94165416 |
| Qwen3.5-2B | 748 | 9 | 0.00701180 |

No VisDoMBench evaluation record or evaluation judgment was used to train or calibrate B98.
