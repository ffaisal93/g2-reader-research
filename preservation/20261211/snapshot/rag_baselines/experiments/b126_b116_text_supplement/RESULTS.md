# B116 with missing-information-only textual supplementation

Full 2,271-question benchmark for base Qwen3-VL-2B-Instruct and Qwen3.5-2B. Cached visual drafts, SEARCH/LOCATE and visual grounding are unchanged. Same BM25 chunks in both text arms. Cached text was generated at 384 tokens; regenerated text uses the same original B108 textual-grounding prompt at 512. Both text arms use the same new solver prompt at 512. The original visual-only B116 solver is rerun at 512 as a budget-matched control. Thinking is off. Frozen Qwen3.5-27B judge; no reference answers enter generation.

## q3

| System | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| VisDoM base | 44.08% (1001) | 54.91% (1247) | 66.14% (1502) | 55.04% |
| B116 visual-only — solver 192 | 43.77% (994) | 51.21% (1163) | 71.55% (1625) | 55.51% |
| B116 visual-only — solver 512 | 44.65% (1014) | 51.48% (1169) | 71.95% (1634) | 56.03% |
| B108 — text 384 / solver 384 | 46.19% (1049) | 55.17% (1253) | 70.54% (1602) | 57.30% |
| B116 + text — text 512 / solver 512 | 45.40% (1031) | 51.92% (1179) | 75.96% (1725) | 57.76% |
| B116 + text — text 384 / solver 512 | 45.62% (1036) | 51.87% (1178) | 76.18% (1730) | 57.89% |

## q35

| System | Strict | Factual | Complete | Average |
|---|---:|---:|---:|---:|
| VisDoM base | 46.81% (1063) | 54.47% (1237) | 64.42% (1463) | 55.23% |
| B108 — text 384 / solver 384 | 49.10% (1115) | 58.87% (1337) | 68.34% (1552) | 58.77% |
| B116 + text — text 512 / solver 512 | 49.05% (1114) | 56.54% (1284) | 75.52% (1715) | 60.37% |
| B116 + text — text 384 / solver 512 | 49.41% (1122) | 56.67% (1287) | 75.69% (1719) | 60.59% |
| B116 visual-only — solver 192 | 50.46% (1146) | 58.30% (1324) | 75.47% (1714) | 61.41% |
| B116 visual-only — solver 512 | 50.95% (1157) | 57.73% (1311) | 76.53% (1738) | 61.73% |

