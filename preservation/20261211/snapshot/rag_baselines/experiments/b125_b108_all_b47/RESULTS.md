# B108 using B47 in every LLM role

Full 2,271-question VisDoMBench, frozen Qwen3.5-27B judge. B47 performs the direct draft, SEARCH, LOCATE, visual GROUND, textual GROUND and final visual-priority SOLVE. No separately trained B82 adapters. Matching cached B47 direct drafts are reused. All other stages are freshly generated. Original B108 prompts, budgets, rendered pages, 1,003,520-pixel cap and shared-SEARCH BM25 retrieval are retained; thinking is off.

## q3

| System | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| visdom_b47 | 42.18% (958) | 54.47% (1237) | 63.58% (1444) | 53.41% |
| B108 all B47 | 42.89% (974) | 55.31% (1256) | 66.27% (1505) | 54.82% |
| b108_base | 46.19% (1049) | 55.17% (1253) | 70.54% (1602) | 57.30% |

## q35

| System | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| B108 all B47 | 46.68% (1060) | 57.60% (1308) | 67.99% (1544) | 57.42% |
| b108_base | 49.10% (1115) | 58.87% (1337) | 68.34% (1552) | 58.77% |
| visdom_b47 | 50.02% (1136) | 57.11% (1297) | 71.73% (1629) | 59.62% |

