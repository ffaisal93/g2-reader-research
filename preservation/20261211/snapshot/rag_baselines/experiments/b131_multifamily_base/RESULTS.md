# Base-only comparison: additional vision-language families

Scoring validation: empty final answers are deterministic failures for Strict, Factual and Complete. Original raw LLM judgments are preserved; derived metrics apply the empty-answer guard.
Gemma-4-E4B has 4.5B effective parameters, approximately 8B including embeddings. SmolVLM2 uses its native 8,192-token context limit; InternVL uses a 32,768-token input context cap to accommodate its native image tokenization; other servers cap input context at 16,384. The source JPEG pixel cap and page selection are matched, while architecture-specific vision tokenization remains native. Full 2,271-question VisDoMBench; identical visual pages and 1,003,520-pixel cap. All model roles freshly generated with the corresponding base checkpoint; no adapters. Thinking off. Text GROUND and B108/B116 final SOLVE use 512 tokens. VisDoM retains the shared dataset-independent instruction and released 512-token readers / 1,000-token fusion. Sorted by ascending average of Strict, Factual and Complete. Parallel rounds describe the deployment dependency schedule, not measured latency.

## Base-only comparison: SmolVLM2-2.2B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 8.15% | 21.58% | 26.90% | 18.88% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 24.97% | 35.40% | 52.75% | 37.71% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 27.61% | 39.50% | 54.43% | 40.51% |
| Base direct | Visual | 1 → 1 round | 27.30% | 37.08% | 59.27% | 41.22% |
| **Best overall by average: Base direct** | **Visual** | **1 → 1 round** | **27.30%** | **37.08%** | **59.27%** | **41.22%** |

## Base-only comparison: Ministral-3-3B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 51.78% | 62.09% | 71.42% | 61.76% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 52.71% | 59.93% | 74.99% | 62.54% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 53.46% | 60.55% | 76.71% | 63.57% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 53.94% | 60.11% | 78.47% | 64.17% |
| **Best overall by average: B116 + text** | **Visual + text** | **6; two parallel pairs → 4 rounds** | **53.94%** | **60.11%** | **78.47%** | **64.17%** |

Ministral VisDoM uses corrected Markdown section parsing and regenerated fusion from the exact cached raw readers. Reader/fusion prompts and token budgets are unchanged. The original failed-format results are preserved; see `experiments/b134_visdom_parser_fix/RESULTS.json`.

## Base-only comparison: Gemma-3-4B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 21.93% | 34.57% | 43.90% | 33.47% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 22.46% | 34.52% | 46.24% | 34.40% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 22.59% | 33.38% | 47.25% | 34.40% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 25.23% | 33.91% | 50.02% | 36.39% |
| **Best overall by average: VisDoM — base reader** | **Visual + text** | **3; one parallel pair → 2 rounds** | **25.23%** | **33.91%** | **50.02%** | **36.39%** |

## Base-only comparison: InternVL3.5-4B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 1.14% | 3.04% | 1.81% | 2.00% |
| Base direct | Visual | 1 → 1 round | 3.65% | 11.36% | 7.18% | 7.40% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 3.48% | 15.41% | 7.71% | 8.87% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 3.92% | 15.81% | 7.71% | 9.14% |
| **Best overall by average: B116 visual-only** | **Visual** | **5; one parallel pair → 4 rounds** | **3.92%** | **15.81%** | **7.71%** | **9.14%** |

## Base-only comparison: Gemma-4-E4B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 29.63% | 49.27% | 49.23% | 42.71% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 31.18% | 51.78% | 50.02% | 44.33% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 40.07% | 57.20% | 59.49% | 52.25% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 50.37% | 66.05% | 63.98% | 60.14% |
| **Best overall by average: VisDoM — base reader** | **Visual + text** | **3; one parallel pair → 2 rounds** | **50.37%** | **66.05%** | **63.98%** | **60.14%** |

