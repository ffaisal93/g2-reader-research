# Qwen3.5 B98: B47 versus prompt-only B82

| Evaluation | Questions | B47 routes | Prompt-B82 routes | EM | Word F1 | Official F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full VisDoMBench | 2271 | 99 | 2172 | 14.05% (319) | 30.54% | 28.10% | 37.74% (857) | 54.91% (1247) | 45.93% (1043) |
| Original subset | 1514 | 64 | 1450 | 21.07% (319) | 36.83% | 33.23% | 43.53% (659) | 54.89% (831) | 53.76% (814) |

Frozen Qwen3.5 B98/B96 selector and training-side threshold; no evaluation label or judgment is used for routing.
