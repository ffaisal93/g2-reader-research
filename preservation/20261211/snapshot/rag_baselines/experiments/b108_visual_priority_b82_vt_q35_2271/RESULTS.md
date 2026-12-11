# B108 visual-priority shared-SEARCH prompt-only B82-VT Qwen3.5-2B

Current B82 SEARCH drives both routes; prompt-only B82 grounding/solve uses VisDoM-style visual priority and rejects missing or conflicting text. Native thinking is disabled.

| Evaluation | N | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full VisDoMBench | 2271 | 16.47% (374) | 41.61% | 38.44% | 49.10% (1115) | 58.87% (1337) | 68.34% (1552) | 0 |
| Original subset | 1514 | 24.64% (373) | 46.58% | 42.19% | 53.17% (805) | 59.51% (901) | 75.89% (1149) | 0 |
