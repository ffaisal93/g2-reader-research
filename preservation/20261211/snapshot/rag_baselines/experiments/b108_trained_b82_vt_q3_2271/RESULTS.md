# B108 visual-priority shared-SEARCH trained-B82-VT Qwen3-2B

Current B82 SEARCH drives both routes; trained-B82 grounding/solve uses VisDoM-style visual priority and rejects missing or conflicting text. Native thinking is disabled.

| Evaluation | N | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full VisDoMBench | 2271 | 12.77% (290) | 38.54% | 35.59% | 42.45% (964) | 54.43% (1236) | 65.26% (1482) | 1 |
| Original subset | 1514 | 19.09% (289) | 42.35% | 38.22% | 45.44% (688) | 51.98% (787) | 75.03% (1136) | 1 |
