# Full B82 Qwen3/Qwen3.5 comparison

All systems use the B82 modular route on every one of the 1,514 questions. The evaluator is Qwen3.5-27B.

| System | EM | Word F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|
| Trained B82 Qwen3 | 18.56% (281) | 40.58% | 40.75% (617) | 50.46% (764) | 66.78% (1011) |
| Prompt-only B82 Qwen3 | 18.10% (274) | 36.98% | 41.48% (628) | 50.07% (758) | 61.62% (933) |
| Prompt-only B82 Qwen3.5 | 21.20% (321) | 36.20% | 41.94% (635) | 53.70% (813) | 51.25% (776) |
| Trained B82 Qwen3.5 | 21.27% (322) | 44.43% | 50.59% (766) | 58.85% (891) | 72.39% (1096) |

## paper_tab

| System | EM | Word F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|
| Prompt-only B82 Qwen3.5 | 11.41% (43) | 31.88% | 25.20% (95) | 40.32% (152) | 35.54% (134) |
| Trained B82 Qwen3 | 5.57% (21) | 31.01% | 25.99% (98) | 41.64% (157) | 49.34% (186) |
| Prompt-only B82 Qwen3 | 9.55% (36) | 29.61% | 26.53% (100) | 39.79% (150) | 40.58% (153) |
| Trained B82 Qwen3.5 | 8.22% (31) | 37.73% | 35.28% (133) | 51.72% (195) | 54.38% (205) |

## slidevqa

| System | EM | Word F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|
| Trained B82 Qwen3 | 37.75% (208) | 46.54% | 49.00% (270) | 56.26% (310) | 74.59% (411) |
| Prompt-only B82 Qwen3 | 35.21% (194) | 45.67% | 51.72% (285) | 56.08% (309) | 72.05% (397) |
| Prompt-only B82 Qwen3.5 | 40.11% (221) | 49.61% | 56.62% (312) | 62.43% (344) | 66.06% (364) |
| Trained B82 Qwen3.5 | 41.74% (230) | 52.80% | 58.44% (322) | 65.15% (359) | 77.68% (428) |

## spiqa

| System | EM | Word F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|
| Prompt-only B82 Qwen3.5 | 9.73% (57) | 26.37% | 38.91% (228) | 54.10% (317) | 47.44% (278) |
| Prompt-only B82 Qwen3 | 7.51% (44) | 33.55% | 41.47% (243) | 51.02% (299) | 65.36% (383) |
| Trained B82 Qwen3 | 8.87% (52) | 41.14% | 42.49% (249) | 50.68% (297) | 70.65% (414) |
| Trained B82 Qwen3.5 | 10.41% (61) | 40.87% | 53.07% (311) | 57.51% (337) | 79.01% (463) |

## Paired prompt-only minus trained

| Comparison | Metric | Gains | Losses | Net | Difference | Exact p |
|---|---|---:|---:|---:|---:|---:|
| Qwen3 prompt minus trained | strict | 195 | 184 | +11 | +0.73 pp | 0.6075 |
| Qwen3 prompt minus trained | factual | 220 | 226 | -6 | -0.40 pp | 0.8129 |
| Qwen3 prompt minus trained | complete | 180 | 258 | -78 | -5.15 pp | 0.0002 |
| Qwen3.5 prompt minus trained | strict | 141 | 272 | -131 | -8.65 pp | 0.0000 |
| Qwen3.5 prompt minus trained | factual | 178 | 256 | -78 | -5.15 pp | 0.0002 |
| Qwen3.5 prompt minus trained | complete | 85 | 405 | -320 | -21.14 pp | 0.0000 |
