# B108 final solver swap: matched development pilot

200 questions per model family. Original B108 direct draft, visual evidence and shared-SEARCH textual evidence are unchanged. Both solver arms use the same inputs and a 512-token output limit. Thinking is off; all inference roles use the base model. Frozen Qwen3.5-27B judges evaluate strict correctness, factual correctness and completeness. These are development-panel results, not untouched-test or full-benchmark scores.

## q3

| System | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| best_recorded_visdom | 48.0% (96) | 61.5% (123) | 65.5% (131) | 58.33% |
| b116_visual_only_512 | 48.0% (96) | 55.5% (111) | 72.5% (145) | 58.67% |
| cached_b108_384 | 49.5% (99) | 60.0% (120) | 67.0% (134) | 58.83% |
| original | 50.0% (100) | 60.0% (120) | 68.0% (136) | 59.33% |
| preserving | 49.5% (99) | 56.5% (113) | 74.0% (148) | 60.00% |

Preserving versus original solver: 14 repairs and 15 harms. Identical answers: 55; strict judge disagreements among identical answers: 0.

## q35

| System | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| original | 49.5% (99) | 59.0% (118) | 65.0% (130) | 57.83% |
| cached_b108_384 | 50.5% (101) | 59.5% (119) | 65.0% (130) | 58.33% |
| preserving | 50.5% (101) | 55.5% (111) | 76.0% (152) | 60.67% |
| b116_visual_only_512 | 53.5% (107) | 57.5% (115) | 76.0% (152) | 62.33% |
| best_recorded_visdom | 55.5% (111) | 62.0% (124) | 72.0% (144) | 63.17% |

Preserving versus original solver: 17 repairs and 15 harms. Identical answers: 13; strict judge disagreements among identical answers: 0.

