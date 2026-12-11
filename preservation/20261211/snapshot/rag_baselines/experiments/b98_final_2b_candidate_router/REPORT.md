# B98 final 2B candidate router

B98 uses the same candidate-aware 2B selector design for both model families. The selector sees the question, predicted taxonomy, B47 answer, B82 answer, and B82 evidence/location notes. Qwen3.5-27B was used only offline to label training-side comparisons. Official evaluation examples and judgments were excluded from fitting and threshold selection.

| Family | Default | Alternate routes | Strict | Factual | Complete | Strict baseline |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-2B | B47 | 86 to B82 | 44.25% (670) | 53.04% (803) | 71.73% (1086) | B47: 44.06% (667) |
| Qwen3.5-2B | B82 | 30 to B47 | 50.92% (771) | 59.05% (894) | 72.85% (1103) | B82: 50.59% (766) |

The runtime contains only 2B models. Family-specific training-side validation thresholds were frozen before evaluation.
