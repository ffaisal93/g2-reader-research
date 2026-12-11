# Draft-aware textual supplementation of B116

Full 2,271-question benchmark, base models only. Direct visual drafts, visual grounding, SEARCH and BM25 chunks are unchanged. Text GROUND sees the direct draft and emits only evidence for missing requested information. The final solver is exactly the same missing-information-only 512-token solver used in B126. Both textual grounding and final solver have 512-token output caps; thinking is off. Frozen Qwen3.5-27B judge.

## q3

| System | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| B116 + draft-aware text — text 512 / solver 512 | 44.17% (1003) | 50.64% (1150) | 72.39% (1644) | 55.73% |
| B116 visual-only — solver 512 | 44.65% (1014) | 51.48% (1169) | 71.95% (1634) | 56.03% |
| B116 + text — text 512 / solver 512 | 45.40% (1031) | 51.92% (1179) | 75.96% (1725) | 57.76% |
| B116 + text — text 384 / solver 512 | 45.62% (1036) | 51.87% (1178) | 76.18% (1730) | 57.89% |

## q35

| System | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| B116 + text — text 512 / solver 512 | 49.05% (1114) | 56.54% (1284) | 75.52% (1715) | 60.37% |
| B116 + text — text 384 / solver 512 | 49.41% (1122) | 56.67% (1287) | 75.69% (1719) | 60.59% |
| B116 + draft-aware text — text 512 / solver 512 | 50.55% (1148) | 57.95% (1316) | 75.91% (1724) | 61.47% |
| B116 visual-only — solver 512 | 50.95% (1157) | 57.73% (1311) | 76.53% (1738) | 61.73% |

