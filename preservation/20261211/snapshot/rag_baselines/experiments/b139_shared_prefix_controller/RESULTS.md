# Shared-prefix adaptive controller

96 reserved questions per model. All policy choices frozen before confirmation grading. Counterfactual replay and actual conditional execution are both evaluated on all96 questions/model.

| Model | Method | Strict correctness | Factual correctness | Completeness | Average | Logical calls |
|---|---|---:|---:|---:|---:|---:|
| q3 | direct | 47.92% | 56.25% | 73.96% | 59.38% | 1.00 |
| q3 | visual | 52.08% | 56.25% | 77.08% | 61.81% | 1.00 |
| q3 | b116_visual | 51.04% | 53.12% | 82.29% | 62.15% | 5.00 |
| q3 | full | 51.04% | 53.12% | 80.21% | 61.46% | 6.00 |
| q3 | b108_priority | 52.08% | 56.25% | 79.17% | 62.50% | 6.00 |
| q3 | fusion | 55.21% | 61.46% | 82.29% | 66.32% | 3.00 |
| q3 | shared_prefix_controller | 54.17% | 60.42% | 82.29% | 65.62% | 2.60 |
| q3 | format_only_gate_replay | 54.17% | 58.33% | 83.33% | 65.28% | 1.19 |
| q3 | random_same_budget_replay | 55.21% | 60.42% | 80.21% | 65.28% | 2.60 |
| q3 | always_reference actual | 55.21% | 61.46% | 82.29% | 66.32% | 3.00 |
| q3 | always_selected actual | 55.21% | 61.46% | 82.29% | 66.32% | 3.00 |
| q3 | cascade actual | 54.17% | 60.42% | 82.29% | 65.62% | 2.60 |
| q35 | direct | 61.46% | 70.83% | 81.25% | 71.18% | 1.00 |
| q35 | visual | 58.33% | 66.67% | 73.96% | 66.32% | 1.00 |
| q35 | b116_visual | 62.50% | 68.75% | 89.58% | 73.61% | 5.00 |
| q35 | full | 61.46% | 66.67% | 85.42% | 71.18% | 6.00 |
| q35 | b108_priority | 62.50% | 68.75% | 81.25% | 70.83% | 6.00 |
| q35 | fusion | 58.33% | 65.62% | 77.08% | 67.01% | 3.00 |
| q35 | shared_prefix_controller | 62.50% | 67.71% | 88.54% | 72.92% | 3.03 |
| q35 | format_only_gate_replay | 61.46% | 70.83% | 81.25% | 71.18% | 1.00 |
| q35 | random_same_budget_replay | 60.42% | 70.83% | 82.29% | 71.18% | 3.03 |
| q35 | always_reference actual | 61.46% | 66.67% | 85.42% | 71.18% | 6.00 |
| q35 | always_selected actual | 61.46% | 66.67% | 85.42% | 71.18% | 6.00 |
| q35 | cascade actual | 62.50% | 67.71% | 88.54% | 72.92% | 3.03 |
| gemma4_e4b | direct | 43.75% | 48.96% | 73.96% | 55.56% | 1.00 |
| gemma4_e4b | visual | 48.96% | 52.08% | 59.38% | 53.47% | 1.00 |
| gemma4_e4b | b116_visual | 45.83% | 55.21% | 71.88% | 57.64% | 5.00 |
| gemma4_e4b | full | 48.96% | 54.17% | 78.12% | 60.42% | 6.00 |
| gemma4_e4b | b108_priority | 43.75% | 52.08% | 70.83% | 55.56% | 6.00 |
| gemma4_e4b | fusion | 62.50% | 67.71% | 81.25% | 70.49% | 3.00 |
| gemma4_e4b | shared_prefix_controller | 62.50% | 66.67% | 81.25% | 70.14% | 1.96 |
| gemma4_e4b | format_only_gate_replay | 61.46% | 66.67% | 80.21% | 69.44% | 1.65 |
| gemma4_e4b | random_same_budget_replay | 60.42% | 66.67% | 79.17% | 68.75% | 1.96 |
| gemma4_e4b | always_reference actual | 62.50% | 67.71% | 81.25% | 70.49% | 3.00 |
| gemma4_e4b | always_selected actual | 62.50% | 67.71% | 81.25% | 70.49% | 3.00 |
| gemma4_e4b | cascade actual | 62.50% | 66.67% | 81.25% | 70.14% | 1.96 |

## Actual conditional execution

GPU time includes feature collection. Wall time is sequential HF execution; parallel critical paths are estimates, not actual parallel serving. Model/head loading is excluded equally.

| Model | Frozen reference | Selected pipeline | Early exits | GPU reduction vs reference | GPU reduction vs selected static | Estimated parallel-path change vs reference |
|---|---|---|---:|---:|---:|---:|
| q3 | fusion | fusion | 19/96 | 12.84% | 12.84% | -31.29% |
| q35 | full | full | 57/96 | 39.18% | 39.18% | 9.55% |
| gemma4_e4b | fusion | fusion | 50/96 | 32.87% | 32.87% | 3.41% |

Primary relevant-source groups are disjoint, while retrieval distractors can overlap; see CANDIDATE_EXPOSURE_AUDIT.json. Point-target flags are pilot checks, not proof of population noninferiority. Source-group intervals, actual/replay agreement and natural-question transfer must be examined before broader success claims.
