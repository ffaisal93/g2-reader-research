# B105 prompt-only B82-VT — Qwen3-2B

Frozen prompt-B82 direct/visual traces plus frozen BM25 textual evidence, followed by one prompt-defined provenance-aware Qwen3-2B solver. Native thinking is disabled.

| Evaluation | N | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full VisDoMBench | 2271 | 11.80% (268) | 39.90% | 37.35% | 47.64% (1082) | 55.66% (1264) | 72.39% (1644) | 0 |
| Original subset | 1514 | 17.57% (266) | 40.61% | 37.09% | 49.60% (751) | 55.22% (836) | 79.06% (1197) | 0 |
