# Standalone joint-draft baseline

One direct call receives the question, five retrieved page images and seven question-pool text chunks. The prompt and 512-token cap match original joint drafting. No checker, adapter, refinement or fusion runs. Quality uses the same frozen reference-conditioned judge on all 2,271 questions. Timing uses separate fresh calls on the same64-question panel after model warmup.

| Model | N | Strict | Factual | Complete | Avg3 | Mean online seconds (64) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-2B-Instruct | 2271 | 38.88 | 47.69 | 65.48 | 50.68 | 4.41 |
| Qwen3.5-2B | 2271 | 45.75 | 53.06 | 72.39 | 57.07 | 6.33 |
| Qwen3.5-4B | 2271 | 62.40 | 68.69 | 83.05 | 71.38 | 8.69 |
| Gemma-4-E4B-it | 2271 | 47.38 | 64.69 | 65.04 | 59.03 | 4.37 |
| Qwen3-VL-32B-Instruct | 2271 | 68.60 | 74.20 | 86.83 | 76.54 | 15.72 |
