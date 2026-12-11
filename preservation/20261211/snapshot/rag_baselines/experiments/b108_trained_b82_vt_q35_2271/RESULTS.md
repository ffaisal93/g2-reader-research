# B108 visual-priority shared-SEARCH trained-B82-VT Qwen3.5-2B

Current B82 SEARCH drives both routes; trained-B82 grounding/solve uses VisDoM-style visual priority and rejects missing or conflicting text. Native thinking is disabled.

| Evaluation | N | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full VisDoMBench | 2271 | 13.30% (302) | 39.92% | 36.57% | 47.29% (1074) | 58.26% (1323) | 67.37% (1530) | 0 |
| Original subset | 1514 | 19.88% (301) | 43.05% | 38.34% | 50.00% (757) | 57.07% (864) | 74.24% (1124) | 0 |
