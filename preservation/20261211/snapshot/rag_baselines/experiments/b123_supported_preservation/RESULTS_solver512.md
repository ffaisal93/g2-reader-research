# Supported-preservation development pilot

Matched 200-question development panel. Both families use base direct drafts and unchanged base B82 SEARCH/LOCATE/GROUND. No adapters. Same solver prompt across families; thinking off. Text reader maximum 512 tokens; solver maximum 512 tokens. Baseline scores are cached original B116 and best recorded full-benchmark VisDoM for each family (Qwen3 base reader; Qwen3.5 B47 reader). This panel has been used for development and is not an untouched test.

## q3

| System | Strict | Factual | Complete | Repairs / harms vs original B116 | Solver truncations |
|---|---:|---:|---:|---:|---:|
| b116 | 47.0% (94) | 55.0% (110) | 72.0% (144) | 0 / 0 | — |
| visual_control | 47.0% (94) | 59.5% (119) | 63.5% (127) | 10 / 10 | 1 |
| best_recorded_visdom | 48.0% (96) | 61.5% (123) | 65.5% (131) | 18 / 16 | — |
| original_visual | 48.0% (96) | 55.5% (111) | 72.5% (145) | 3 / 1 | 1 |
| text_supplement | 49.5% (99) | 59.5% (119) | 66.0% (132) | 17 / 12 | 3 |

## q35

| System | Strict | Factual | Complete | Repairs / harms vs original B116 | Solver truncations |
|---|---:|---:|---:|---:|---:|
| text_supplement | 46.0% (92) | 51.0% (102) | 72.0% (144) | 15 / 30 | 17 |
| visual_control | 52.5% (105) | 60.0% (120) | 68.0% (136) | 9 / 11 | 2 |
| b116 | 53.5% (107) | 57.5% (115) | 75.5% (151) | 0 / 0 | — |
| original_visual | 53.5% (107) | 57.5% (115) | 76.0% (152) | 0 / 0 | 0 |
| best_recorded_visdom | 55.5% (111) | 62.0% (124) | 72.0% (144) | 28 / 24 | — |

