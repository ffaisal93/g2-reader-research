# B108 visual-priority shared-SEARCH B82-VT Qwen3-2B

Current B82 SEARCH drives both routes; the final Qwen3-2B solve uses VisDoM-style visual priority and rejects missing or conflicting text. Native thinking is disabled.

| Evaluation | N | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full VisDoMBench | 2271 | 13.78% (313) | 40.80% | 37.91% | 46.19% (1049) | 55.17% (1253) | 70.54% (1602) | 0 |
| Original subset | 1514 | 20.54% (311) | 43.32% | 39.33% | 48.68% (737) | 55.35% (838) | 76.88% (1164) | 0 |
