# VisDoM system with 2B readers on full VisDoMBench

Released visual-reader, textual-reader, and answer-fusion prompts; ColQwen2-v0.1 top-five visual pages at the same 1,003,520-pixel cap as B47/B82, and BM25 top-five 3,000/300 text chunks.

| Reader | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-2B | 9.91% (225) | 39.66% | 36.96% | 44.08% (1001) | 55.26% (1255) | 65.21% (1481) | 18 |
| Qwen3.5-2B | 10.74% (244) | 39.87% | 36.91% | 47.82% (1086) | 56.41% (1281) | 66.09% (1501) | 35 |

## Original 1,514-question subset

| Reader | EM | Word F1 | Official F1 | Strict | Factual | Complete | Empty |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-2B | 14.73% (223) | 39.77% | 36.06% | 47.16% (714) | 54.82% (830) | 72.32% (1095) | 14 |
| Qwen3.5-2B | 15.85% (240) | 39.34% | 35.24% | 50.86% (770) | 56.94% (862) | 70.94% (1074) | 25 |
