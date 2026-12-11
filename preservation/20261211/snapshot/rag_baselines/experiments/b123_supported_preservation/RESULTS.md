# Supported-preservation development pilot

Matched 200-question development panel. Both families use base direct drafts and unchanged base B82 SEARCH/LOCATE/GROUND. No adapters. Same solver prompt across families; thinking off. Text reader maximum 512 tokens; solver maximum 192 tokens. Baseline scores are cached original B116 and best recorded full-benchmark VisDoM for each family (Qwen3 base reader; Qwen3.5 B47 reader). This panel has been used for development and is not an untouched test.

## q3

| System | Strict | Factual | Complete | Repairs / harms vs original B116 | Solver truncations |
|---|---:|---:|---:|---:|---:|
| b116 | 47.0% (94) | 55.0% (110) | 72.0% (144) | 0 / 0 | — |
| visual_control | 47.5% (95) | 60.0% (120) | 63.5% (127) | 10 / 9 | 5 |
| text_supplement | 47.5% (95) | 59.5% (119) | 64.0% (128) | 16 / 15 | 9 |
| best_recorded_visdom | 48.0% (96) | 61.5% (123) | 65.5% (131) | 18 / 16 | — |

## q35

| System | Strict | Factual | Complete | Repairs / harms vs original B116 | Solver truncations |
|---|---:|---:|---:|---:|---:|
| text_supplement | 38.5% (77) | 56.0% (112) | 55.0% (110) | 14 / 44 | 75 |
| visual_control | 51.5% (103) | 58.0% (116) | 65.0% (130) | 9 / 13 | 7 |
| b116 | 53.5% (107) | 57.5% (115) | 75.5% (151) | 0 / 0 | — |
| best_recorded_visdom | 55.5% (111) | 62.0% (124) | 72.0% (144) | 28 / 24 | — |

