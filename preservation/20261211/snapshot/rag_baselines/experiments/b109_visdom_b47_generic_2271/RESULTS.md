# VisDoM with one dataset-independent instruction with B47 readers on full VisDoMBench

One shared answer instruction for every dataset; shared released evidence/reasoning and fusion templates; ColQwen2-v0.1 top-five visual pages at the same 1,003,520-pixel cap as B47/B82, and BM25 top-five 3,000/300 text chunks.

| Reader | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 B47 | 7.35% (167) | 37.07% | 34.53% | 42.18% (958) | 54.47% (1237) | 63.58% (1444) | 19 |
| Qwen3.5 B47 | 9.60% (218) | 38.57% | 36.50% | 50.02% (1136) | 57.11% (1297) | 71.73% (1629) | 27 |

## Original 1,514-question subset

| Reader | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 B47 | 10.77% (163) | 37.11% | 33.60% | 44.78% (678) | 52.71% (798) | 71.60% (1084) | 12 |
| Qwen3.5 B47 | 14.27% (216) | 39.07% | 36.34% | 53.63% (812) | 58.12% (880) | 79.26% (1200) | 8 |
