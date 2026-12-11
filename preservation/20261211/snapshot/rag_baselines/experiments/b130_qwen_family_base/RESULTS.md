# Base-only comparison: five additional Qwen vision models

Scoring validation: empty final answers are deterministic failures for Strict, Factual and Complete. Original raw LLM judgments are preserved; derived metrics apply the empty-answer guard.
Full 2,271-question VisDoMBench; identical visual pages and 1,003,520-pixel cap. All model roles freshly generated with the corresponding base checkpoint; no adapters. Thinking off. Text GROUND and B108/B116 final SOLVE use 512 tokens. VisDoM retains the shared dataset-independent instruction and released 512-token readers / 1,000-token fusion. Sorted by ascending average of Strict, Factual and Complete. Parallel rounds describe the deployment dependency schedule, not measured latency.

## Base-only comparison: Qwen3-VL-4B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 52.80% | 62.04% | 73.84% | 62.89% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 54.82% | 63.06% | 75.91% | 64.60% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 57.29% | 66.53% | 74.33% | 66.05% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 57.33% | 65.08% | 79.26% | 67.22% |
| **Best overall by average: B116 + text** | **Visual + text** | **6; two parallel pairs → 4 rounds** | **57.33%** | **65.08%** | **79.26%** | **67.22%** |

## Base-only comparison: Qwen3.5-0.8B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 28.80% | 41.83% | 50.37% | 40.33% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 31.70% | 41.39% | 57.86% | 43.65% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 35.18% | 47.73% | 56.45% | 46.46% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 36.99% | 48.48% | 58.74% | 48.07% |
| **Best overall by average: B116 visual-only** | **Visual** | **5; one parallel pair → 4 rounds** | **36.99%** | **48.48%** | **58.74%** | **48.07%** |

## Base-only comparison: Qwen2.5-VL-3B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 39.15% | 48.88% | 67.72% | 51.92% |
| Base direct | Visual | 1 → 1 round | 43.42% | 56.32% | 64.95% | 54.90% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 43.37% | 55.04% | 66.75% | 55.06% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 43.42% | 54.78% | 68.08% | 55.42% |
| **Best overall by average: B116 visual-only** | **Visual** | **5; one parallel pair → 4 rounds** | **43.42%** | **54.78%** | **68.08%** | **55.42%** |

