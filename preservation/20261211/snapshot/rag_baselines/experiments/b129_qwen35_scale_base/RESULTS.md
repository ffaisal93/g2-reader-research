# Base-only scaling: Qwen3.5-4B and 9B

Scoring validation: empty final answers are deterministic failures for Strict, Factual and Complete. Original raw LLM judgments are preserved; derived metrics apply the empty-answer guard.
Full 2,271-question VisDoMBench; identical visual pages and 1,003,520-pixel cap. All model roles freshly generated with the corresponding base checkpoint; no adapters. Thinking off. Text GROUND and B108/B116 final SOLVE use 512 tokens. VisDoM retains the shared dataset-independent instruction and released 512-token readers / 1,000-token fusion. Sorted by ascending average of Strict, Factual and Complete. Parallel rounds describe the deployment dependency schedule, not measured latency.

## Base-only comparison: Qwen3.5-4B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 51.43% | 69.09% | 65.26% | 61.93% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 58.61% | 67.64% | 76.13% | 67.46% |
| B108 | Visual + text | 6; two parallel pairs → 4 rounds | 60.59% | 69.35% | 76.31% | 68.75% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 61.38% | 69.62% | 76.49% | 69.16% |
| B116 + draft-aware text | Visual + text | 6; two parallel pairs → 4 rounds | 61.16% | 69.04% | 79.61% | 69.94% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 61.38% | 68.96% | 81.29% | 70.54% |
| **Best overall by average: B116 + text** | **Visual + text** | **6; two parallel pairs → 4 rounds** | **61.38%** | **68.96%** | **81.29%** | **70.54%** |

## Base-only comparison: Qwen3.5-9B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 53.50% | 72.57% | 66.80% | 64.29% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 63.63% | 72.17% | 78.16% | 71.32% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 64.38% | 71.38% | 82.08% | 72.61% |
| B108 | Visual + text | 6; two parallel pairs → 4 rounds | 65.96% | 73.10% | 79.88% | 72.98% |
| B116 + draft-aware text | Visual + text | 6; two parallel pairs → 4 rounds | 65.48% | 71.69% | 83.97% | 73.71% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 65.96% | 71.91% | 84.54% | 74.14% |
| **Best overall by average: B116 + text** | **Visual + text** | **6; two parallel pairs → 4 rounds** | **65.96%** | **71.91%** | **84.54%** | **74.14%** |

