# VisDoM with one dataset-independent instruction on full VisDoMBench

One shared answer instruction for every dataset; shared released evidence/reasoning and fusion templates; ColQwen2-v0.1 top-five visual pages at the same 1,003,520-pixel cap as B47/B82, and BM25 top-five 3,000/300 text chunks.

| Reader | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-2B | 7.93% (180) | 38.02% | 35.33% | 44.08% (1001) | 54.91% (1247) | 66.14% (1502) | 14 |
| Qwen3.5-2B | 10.39% (236) | 36.93% | 34.93% | 46.81% (1063) | 54.47% (1237) | 64.42% (1463) | 57 |

## Original 1,514-question subset

| Reader | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-2B | 11.69% (177) | 38.21% | 34.56% | 47.23% (715) | 54.36% (823) | 74.17% (1123) | 10 |
| Qwen3.5-2B | 15.52% (235) | 37.74% | 35.07% | 50.00% (757) | 54.89% (831) | 70.81% (1072) | 35 |
