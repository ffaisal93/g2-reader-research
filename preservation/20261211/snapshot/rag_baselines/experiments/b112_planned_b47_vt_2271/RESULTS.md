# B112 full 2,271-question evaluation

B112 uses B82 SEARCH planning, parallel trained-B47 visual and BM25-text readers, and visual-priority answer fusion. All rows use the same five retrieved page images as the matched VisDoM evaluation and the frozen Qwen3.5-27B strict/factual/completeness judge.

| Family | B82 components | Strict | Factual | Complete |
|---|---|---:|---:|---:|
| Qwen3-2B | Prompt-only | **47.03% (1068)** | **57.95% (1316)** | **66.40% (1508)** |
| Qwen3-2B | Trained | 46.59% (1058) | 57.29% (1301) | 67.90% (1542) |
| Qwen3.5-2B | Prompt-only | 43.06% (978) | 51.61% (1172) | 64.99% (1476) |
| Qwen3.5-2B | Trained | **48.39% (1099)** | **57.82% (1313)** | **69.35% (1575)** |

Matched VisDoM-B47 baselines:

| Family | Strict | Factual | Complete | B112 conclusion |
|---|---:|---:|---:|---|
| Qwen3-2B | 42.18% (958) | 54.47% (1237) | 63.58% (1444) | Prompt-B112 wins all three metrics |
| Qwen3.5-2B | 50.02% (1136) | 57.11% (1297) | 71.73% (1629) | Trained-B112 wins factuality only; final fusion needs improvement |

The B113 balanced diagnostic showed that B108 and B112 are strongly complementary, but free-form answer rewriting did not retain enough B108 wins. B114 therefore tests conservative candidate selection without rewriting either answer.
