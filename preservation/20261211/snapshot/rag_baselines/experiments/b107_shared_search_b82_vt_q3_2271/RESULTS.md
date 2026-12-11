# B107 shared-SEARCH prompt B82-VT Qwen3-2B

Current B82 SEARCH output drives both visual location and BM25 retrieval; generic prompt text grounding and guarded Qwen3-2B solve. Native thinking is disabled.

| Evaluation | N | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full VisDoMBench | 2271 | 11.36% (258) | 39.01% | 36.48% | 47.16% (1071) | 55.53% (1261) | 72.04% (1636) | 0 |
| Original subset | 1514 | 16.84% (255) | 39.42% | 35.96% | 48.15% (729) | 55.28% (837) | 77.34% (1171) | 0 |
