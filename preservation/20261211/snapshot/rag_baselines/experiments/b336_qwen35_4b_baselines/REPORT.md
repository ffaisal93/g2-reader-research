# Matched Qwen3.5-4B fixed baselines

Phase: **complete**

Complete: 2271/2,271 questions; each provides all five fixed methods.

| Method | Strict | Factual | Complete | Avg3 | Mean online s |
|---|---:|---:|---:|---:|---:|
| Visual RAG | 52.62 | 70.41 | 65.65 | 62.89 | 6.747 |
| Text RAG | 43.86 | 57.16 | 63.36 | 54.79 | 4.930 |
| Modality fusion | 64.07 | 71.07 | 79.61 | 71.58 | 52.270 |
| DR-V | 58.39 | 68.43 | 75.47 | 67.43 | 21.564 |
| DR-VT | 62.35 | 69.53 | 81.42 | 71.10 | 27.957 |

Same B334 question-specific pools, BGE@7 text, fixed five page images, role prompts, caps and decoding; original-query retrieval is precomputed and excluded from timing, while DR-VT includes Search-query retrieval. Eight one-GPU readers run per node; comparisons are separate allocations. No model-specific checker or route policy is borrowed from a 2B model. Those learned methods remain pending separate 4B training.
