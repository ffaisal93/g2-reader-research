# Current evaluation results

B112 and the original base-model solver-192 baseline are excluded from final comparisons. The leading four tables use the selected 512-token B108/B116 protocol; older budget-specific results below are retained as history.

## Organized comparison: base models only

All rows below cover the full 2,271-question VisDoMBench evaluation. Systems are sorted by ascending average: (Strict + Factual + Complete) / 3. In all B108/B116 rows in the leading four tables, text GROUND and final SOLVE use 512 maximum output tokens, with thinking off. Cached direct drafts and upstream visual stages are unchanged. Direct-model and VisDoM rows retain their measured reference settings; VisDoM uses its released reader/fusion budgets.

### Base-only comparison: Qwen3-VL-2B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 36.50% | 47.51% | 59.05% | 47.69% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 44.08% | 54.91% | 66.14% | 55.04% |
| B116 + draft-aware text | Visual + text | 6; two parallel pairs → 4 rounds | 44.17% | 50.64% | 72.39% | 55.73% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 44.65% | 51.48% | 71.95% | 56.03% |
| B108 | Visual + text | 6; two parallel pairs → 4 rounds | 45.93% | 54.43% | 71.11% | 57.16% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 45.40% | 51.92% | 75.96% | 57.76% |
| **Best overall by average: B116 + text** | **Visual + text** | **6; two parallel pairs → 4 rounds** | **45.40%** | **51.92%** | **75.96%** | **57.76%** |

### Base-only comparison: Qwen3.5-2B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 41.08% | 52.18% | 60.28% | 51.18% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 46.81% | 54.47% | 64.42% | 55.23% |
| B108 | Visual + text | 6; two parallel pairs → 4 rounds | 48.97% | 58.56% | 69.00% | 58.84% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 49.05% | 56.54% | 75.52% | 60.37% |
| B116 + draft-aware text | Visual + text | 6; two parallel pairs → 4 rounds | 50.55% | 57.95% | 75.91% | 61.47% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 50.95% | 57.73% | 76.53% | 61.73% |
| **Best overall by average: B116 visual-only** | **Visual** | **5; one parallel pair → 4 rounds** | **50.95%** | **57.73%** | **76.53%** | **61.73%** |

B116 + text uses the missing-information-only preserving solver. B116 + draft-aware text additionally supplies the direct draft to text GROUND. In the B47-based B116 rows, only the direct draft uses trained B47; all B82 evidence roles and the final solver use base. B108 all-B47 uses B47 in every role. These prompts were developed using prior benchmark diagnostics.

The matched 512-token B47-draft and B108 evaluations are complete. Measured scores, paired base-draft comparisons, protocol and raw records are in `experiments/b128_matched_512/RESULTS.md`, `RESULTS.json`, and `MANIFEST.json`. The earlier base-draft B116 results are in `experiments/b126_b116_text_supplement` and `experiments/b127_draft_aware_text_supplement`. Historical 384-token results are not relabeled as 512-token results.

<!-- B129 BASE SCALE START -->

# Base-only scaling: Qwen3.5-4B and 9B

Full 2,271-question VisDoMBench; identical visual pages and 1,003,520-pixel cap. All model roles freshly generated with the corresponding base checkpoint; no adapters. Thinking off. Text GROUND and B108/B116 final SOLVE use 512 tokens. VisDoM retains the shared dataset-independent instruction and released 512-token readers / 1,000-token fusion. Sorted by ascending average of Strict, Factual and Complete. Parallel rounds describe the deployment dependency schedule, not measured latency.

## Base-only comparison: Qwen3.5-4B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 51.43% | 69.09% | 65.26% | 61.93% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 58.61% | 67.64% | 76.13% | 67.46% |
| B108 | Visual + text | 6; two parallel pairs → 4 rounds | 60.59% | 69.35% | 76.31% | 68.75% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 61.43% | 69.66% | 76.53% | 69.21% |
| B116 + draft-aware text | Visual + text | 6; two parallel pairs → 4 rounds | 61.16% | 69.04% | 79.61% | 69.94% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 61.38% | 68.96% | 81.29% | 70.54% |
| **Best overall by average: B116 + text** | **Visual + text** | **6; two parallel pairs → 4 rounds** | **61.38%** | **68.96%** | **81.29%** | **70.54%** |

## Base-only comparison: Qwen3.5-9B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 53.50% | 72.57% | 66.80% | 64.29% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 63.72% | 72.26% | 78.25% | 71.41% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 64.38% | 71.38% | 82.08% | 72.61% |
| B108 | Visual + text | 6; two parallel pairs → 4 rounds | 65.96% | 73.10% | 79.88% | 72.98% |
| B116 + draft-aware text | Visual + text | 6; two parallel pairs → 4 rounds | 65.48% | 71.69% | 83.97% | 73.71% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 65.96% | 71.91% | 84.54% | 74.14% |
| **Best overall by average: B116 + text** | **Visual + text** | **6; two parallel pairs → 4 rounds** | **65.96%** | **71.91%** | **84.54%** | **74.14%** |


<!-- B129 BASE SCALE END -->

<!-- B130 QWEN FAMILIES START -->

# Base-only comparison: five additional Qwen vision models

Full 2,271-question VisDoMBench; identical visual pages and 1,003,520-pixel cap. All model roles freshly generated with the corresponding base checkpoint; no adapters. Thinking off. Text GROUND and B108/B116 final SOLVE use 512 tokens. VisDoM retains the shared dataset-independent instruction and released 512-token readers / 1,000-token fusion. Sorted by ascending average of Strict, Factual and Complete. Parallel rounds describe the deployment dependency schedule, not measured latency.

## Base-only comparison: Qwen3-VL-4B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 52.80% | 62.04% | 73.84% | 62.89% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 54.82% | 63.06% | 75.91% | 64.60% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 57.29% | 66.53% | 74.33% | 66.05% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 57.33% | 65.08% | 79.26% | 67.22% |
| **Best overall by average: B116 + text** | **Visual + text** | **6; two parallel pairs → 4 rounds** | **57.33%** | **65.08%** | **79.26%** | **67.22%** |

## Base-only comparison: Qwen3.5-0.8B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| Base direct | Visual | 1 → 1 round | 28.80% | 41.83% | 50.37% | 40.33% |
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 31.88% | 41.57% | 58.08% | 43.84% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 35.18% | 47.73% | 56.45% | 46.46% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 36.99% | 48.48% | 58.74% | 48.07% |
| **Best overall by average: B116 visual-only** | **Visual** | **5; one parallel pair → 4 rounds** | **36.99%** | **48.48%** | **58.74%** | **48.07%** |

## Base-only comparison: Qwen2.5-VL-3B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| VisDoM — base reader | Visual + text | 3; one parallel pair → 2 rounds | 39.28% | 49.01% | 67.86% | 52.05% |
| Base direct | Visual | 1 → 1 round | 43.42% | 56.32% | 64.95% | 54.90% |
| B116 + text | Visual + text | 6; two parallel pairs → 4 rounds | 43.37% | 55.04% | 66.75% | 55.06% |
| B116 visual-only | Visual | 5; one parallel pair → 4 rounds | 43.42% | 54.78% | 68.08% | 55.42% |
| **Best overall by average: B116 visual-only** | **Visual** | **5; one parallel pair → 4 rounds** | **43.42%** | **54.78%** | **68.08%** | **55.42%** |


<!-- B130 QWEN FAMILIES END -->

## Organized comparison: trained B47 with prompt-based supporting roles

These rows also cover all 2,271 questions. B47 direct and VisDoM use the trained B47 reader. B108 all-B47 uses B47 in every role. Each B116 row below uses a B47 direct draft with base B82 evidence and a base final solver; no separately trained B82 adapters are used. Text and final solver limits are 512 for the matched B108/B116 comparisons.

### B47-based comparison: Qwen3-VL-2B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| B47 direct | Visual | 1 → 1 round | 40.60% | 55.66% | 62.57% | 52.94% |
| VisDoM — B47 reader | Visual + text | 3; one parallel pair → 2 rounds | 42.18% | 54.47% | 63.58% | 53.41% |
| B108 all-B47 | Visual + text | 6; two parallel pairs → 4 rounds | 42.76% | 55.57% | 66.62% | 54.98% |
| B116 visual-only: B47 draft + base B82 | Visual | 5; one parallel pair → 4 rounds | 43.15% | 52.09% | 69.88% | 55.04% |
| B116 + draft-aware text: B47 draft + base B82 | Visual + text | 6; two parallel pairs → 4 rounds | 43.55% | 53.32% | 70.15% | 55.67% |
| B116 + text: B47 draft + base B82 | Visual + text | 6; two parallel pairs → 4 rounds | 44.96% | 53.37% | 72.35% | 56.89% |
| **Best overall by average: B116 + text: B47 draft + base B82** | **Visual + text** | **6; two parallel pairs → 4 rounds** | **44.96%** | **53.37%** | **72.35%** | **56.89%** |

### B47-based comparison: Qwen3.5-2B

| System | Offline ingestion | LLM calls / parallelism → sequential rounds | Strict | Factual | Complete | Average |
|---|---|---|---:|---:|---:|---:|
| B47 direct | Visual | 1 → 1 round | 44.65% | 54.12% | 69.18% | 55.98% |
| B108 all-B47 | Visual + text | 6; two parallel pairs → 4 rounds | 46.28% | 57.07% | 67.94% | 57.10% |
| VisDoM — B47 reader | Visual + text | 3; one parallel pair → 2 rounds | 50.02% | 57.11% | 71.73% | 59.62% |
| B116 + text: B47 draft + base B82 | Visual + text | 6; two parallel pairs → 4 rounds | 47.20% | 54.69% | 77.01% | 59.64% |
| B116 + draft-aware text: B47 draft + base B82 | Visual + text | 6; two parallel pairs → 4 rounds | 48.35% | 55.61% | 76.35% | 60.11% |
| B116 visual-only: B47 draft + base B82 | Visual | 5; one parallel pair → 4 rounds | 48.79% | 55.88% | 76.97% | 60.55% |
| **Best overall by average: B116 visual-only: B47 draft + base B82** | **Visual** | **5; one parallel pair → 4 rounds** | **48.79%** | **55.88%** | **76.97%** | **60.55%** |

**B108 all-B47 evaluation is complete:** both model families have 2,271 predictions and frozen-judge evaluations. Every LLM role uses the corresponding B47 checkpoint, with no B82 adapters. Original B108 stage budgets are retained. Artifacts: `experiments/b125_b108_all_b47/RESULTS.md`, `RESULTS.json`, and `MANIFEST.json`.

Call counts describe a complete logical inference pipeline, excluding ingestion, retries and evaluation judges; reusing cached stages during an experiment does not reduce this deployment count. Parallel rounds are potential dependency-based schedules, not measured latency or reduced total compute:

- VisDoM: (visual reader ∥ text reader) → fusion.
- B116: (direct draft ∥ SEARCH) → LOCATE → visual GROUND → preserving SOLVE.
- B108: (direct draft ∥ SEARCH) → (LOCATE ∥ text GROUND) → visual GROUND → visual-priority SOLVE.

## Full VisDoMBench: 2,271 questions

This is the complete official five-dataset benchmark: PaperTab (377), FeTaTab (350), SciGraphQA (407), SPIQA (586), and SlideVQA (551). Retrieval uses the released `vidore/colqwen2-v0.1` path with the top five rendered pages. `Word F1` retains this project's multi-reference normalization; `Official F1` exactly reproduces VisDoM's released literal `eval.py`. Both tables are in ascending order of strict correctness.

### Qwen3-2B

| Rank | System | EM | Word F1 | Official F1 | Strict | Factual | Complete |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Base | 2.77% (63) | 24.50% | 23.48% | 36.50% (829) | 47.51% (1079) | 59.05% (1341) |
| 2 | Trained B82 | 12.42% (282) | 37.20% | 34.76% | 37.25% (846) | 52.97% (1203) | 57.64% (1309) |
| 3 | Prompt-only B82 | 12.15% (276) | 35.25% | 32.63% | 39.28% (892) | 51.74% (1175) | 56.36% (1280) |
| 4 | **B116 visual-only: direct B47 + trained B82 — solver 192** | — | — | — | **39.41% (895)** | **51.87% (1178)** | **64.95% (1475)** |
| 5 | **B116 visual-only: direct base + trained B82 — solver 192** | — | — | — | **39.89% (906)** | **50.15% (1139)** | **65.65% (1491)** |
| 6 | B47 | 13.69% (311) | 40.22% | 37.52% | 40.60% (922) | 55.66% (1264) | **62.57% (1421)** |
| 7 | **B98 B47/B82 selector** | **13.87% (315)** | **40.37%** | **37.64%** | **40.69% (924)** | **55.92% (1270)** | 62.26% (1414) |
| 8 | **B98 B47/prompt-B82 selector** | **14.18% (322)** | **40.78%** | **38.09%** | **41.30% (938)** | **56.01% (1272)** | **62.92% (1429)** |
| 9 | **VisDoM visual+text fusion, B47 reader, shared instruction** | **7.35% (167)** | **37.07%** | **34.53%** | **42.18% (958)** | **54.47% (1237)** | **63.58% (1444)** |
| 10 | **B108 trained-B82 visual-priority shared-SEARCH B82-VT — text 384 / solver 384** | **12.77% (290)** | **38.54%** | **35.59%** | **42.45% (964)** | **54.43% (1236)** | **65.26% (1482)** |
| 11 | **B116 visual-only: direct B47 + base B82 — solver 192** | — | — | — | **42.76% (971)** | **52.49% (1192)** | **69.26% (1573)** |
| 12 | **B108 all-B47, shared-SEARCH visual-priority — text 384 / solver 384** | — | — | — | **42.89% (974)** | **55.31% (1256)** | **66.27% (1505)** |
| 13 | VisDoM visual+text fusion, base reader, shared instruction | 7.93% (180) | 38.02% | 35.33% | **44.08% (1001)** | 54.91% (1247) | **66.14% (1502)** |
| 14 | B116 + draft-aware text — text 512 / solver 512 | — | — | — | 44.17% (1003) | 50.64% (1150) | 72.39% (1644) |
| 15 | B116 visual-only — solver 512 | — | — | — | 44.65% (1014) | 51.48% (1169) | 71.95% (1634) |
| 16 | B116 + text — text 384 / solver 512 | — | — | — | 45.62% (1036) | 51.87% (1178) | 76.18% (1730) |
| 17 | **B108 visual-priority shared-SEARCH prompt-only B82-VT — text 384 / solver 384** | **13.78% (313)** | **40.80%** | **37.91%** | **46.19% (1049)** | **55.17% (1253)** | **70.54% (1602)** |

### Qwen3.5-2B

| Rank | System | EM | Word F1 | Official F1 | Strict | Factual | Complete |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Prompt-only B82 | 14.13% (321) | 29.60% | 27.11% | 36.20% (822) | 53.72% (1220) | 43.33% (984) |
| 2 | **B98 B47/prompt-B82 selector** | **14.05% (319)** | **30.54%** | **28.10%** | **37.74% (857)** | **54.91% (1247)** | **45.93% (1043)** |
| 3 | Base | 1.32% (30) | 21.87% | 21.33% | 41.08% (933) | 52.18% (1185) | 60.28% (1369) |
| 4 | **B116 visual-only: direct base + trained B82 — solver 192** | — | — | — | **41.57% (944)** | **59.00% (1340)** | **60.02% (1363)** |
| 5 | **B116 visual-only: direct B47 + trained B82 — solver 192** | — | — | — | **43.68% (992)** | **57.33% (1302)** | **66.36% (1507)** |
| 6 | B47 | 9.34% (212) | 34.56% | 32.74% | 44.65% (1014) | 54.12% (1229) | **69.18% (1571)** |
| 7 | **B108 all-B47, shared-SEARCH visual-priority — text 384 / solver 384** | — | — | — | **46.68% (1060)** | **57.60% (1308)** | **67.99% (1544)** |
| 8 | VisDoM visual+text fusion, base reader, shared instruction | 10.39% (236) | 36.93% | 34.93% | 46.81% (1063) | 54.47% (1237) | 64.42% (1463) |
| 9 | Trained B82 | **14.22% (323)** | 40.56% | 37.48% | 46.85% (1064) | 59.27% (1346) | 65.39% (1485) |
| 10 | **B98 B47/B82 selector** | 14.13% (321) | **40.63%** | **37.53%** | **47.16% (1071)** | **59.45% (1350)** | 65.83% (1495) |
| 11 | **B108 trained-B82 visual-priority shared-SEARCH B82-VT — text 384 / solver 384** | **13.30% (302)** | **39.92%** | **36.57%** | **47.29% (1074)** | **58.26% (1323)** | **67.37% (1530)** |
| 12 | **B116 visual-only: direct B47 + base B82 — solver 192** | — | — | — | **48.35% (1098)** | **55.97% (1271)** | **76.27% (1732)** |
| 13 | **B108 visual-priority shared-SEARCH prompt-only B82-VT — text 384 / solver 384** | **16.47% (374)** | **41.61%** | **38.44%** | **49.10% (1115)** | **58.87% (1337)** | **68.34% (1552)** |
| 14 | B116 + text — text 384 / solver 512 | — | — | — | 49.41% (1122) | 56.67% (1287) | 75.69% (1719) |
| 15 | **VisDoM visual+text fusion, B47 reader, shared instruction** | **9.60% (218)** | **38.57%** | **36.50%** | **50.02% (1136)** | **57.11% (1297)** | **71.73% (1629)** |
| 16 | **B115 VisDoM/planned-B47 strict selector** | — | — | — | **50.24% (1141)** | **57.16% (1298)** | **72.39% (1644)** |
| 17 | B116 + draft-aware text — text 512 / solver 512 | — | — | — | 50.55% (1148) | 57.95% (1316) | 75.91% (1724) |
| 18 | B116 visual-only — solver 512 | — | — | — | 50.95% (1157) | 57.73% (1311) | 76.53% (1738) |

B116 reuses the prompt-B82 direct draft and grounded visual evidence, but replaces its lossy final solver with one short Qwen3.5-2B editor call. The editor preserves the direct draft by default, corrects only explicit same-field contradictions, and must retain all requested entities, values, units, comparisons, and explanations. Its prompt was designed after failure analysis on this benchmark and selected on a balanced 150-question panel from the benchmark. The complete 2,271-question result is therefore a confirmed benchmark improvement that requires external-benchmark validation, not an untouched-test-set result.

The B116 component matrix is complete: all eight variants have 2,271 predictions and judgments. In the new rows, `base B82` uses base SEARCH/LOCATE/GROUND/SOLVE; `trained B82` uses the corresponding trained components, including SOLVE. Every variant uses the same preserving prompt and 192-token solver limit, with visual evidence only. The existing Qwen3.5 B116 row is the direct-base + base-B82 variant. All-base has the highest full-benchmark strict correctness within this matrix for both model families. Scores and split breakdowns: `experiments/b121_b116_component_matrix/RESULTS.json`.

### Text integration into B116: development pilot only

The following rows use the same 200-question panel (40 per dataset), excluding B116's earlier 150-question panel. They are not full-benchmark scores. The compact textual reader keeps the 512-token limit, puts its answer first, and asks for concise evidence and references while allowing calculations, paraphrases, and all required answer items. The final preserving solver retains B116's 192-token limit.

| System | Strict | Factual | Complete | B116-only wins retained / 24 | VisDoM-only wins recovered / 28 |
|---|---:|---:|---:|---:|---:|
| Compact text + B47 preserving solver | 47.5% (95) | 51.5% (103) | 74.0% (148) | 11 | 14 |
| Compact text + base preserving solver | 48.5% (97) | 53.5% (107) | 77.5% (155) | 12 | 9 |
| Text-guided revised visual grounding (B122) | 50.5% (101) | 57.5% (115) | 74.0% (148) | 19 | 11 |
| Revised visual grounding without text (B122 control) | 51.5% (103) | 57.5% (115) | 71.0% (142) | 15 | 7 |
| Earlier shared-SEARCH text notes + base preserving solver | 54.0% (108) | 59.5% (119) | 74.5% (149) | 20 | 10 |
| VisDoM+B47, released Qwen limits and shared instruction | 55.5% (111) | 62.0% (124) | 72.0% (144) | 0 | 28 |

On this matched panel, compact textual output reduces base-reader truncations from 178/200 to 15/200 and B47-reader truncations from 154/200 to 0/200. Mean textual output falls to 258 and 175 tokens respectively. However, incorrect textual entity/value bindings still overwrite correct visual answers. Neither compact-text candidate is promoted into the full-benchmark ranking; B116 remains the established visual-only result. Detailed artifacts: `experiments/b120_compact_text/pilot/RESULTS.md` and `RESULTS.json`.

### Supported-preservation solver: 200-question development pilot, 512-token output

Both model families reuse the original base direct draft and unchanged base B82 visual grounding. The new solver preserves supported draft content and checks requested items. The text arm additionally receives an answer-first base textual reader response and its original-question BM25 source passages. It does not reuse the exact B108 shared-SEARCH text notes. Thinking is off; final solver maximum is 512 for all new arms. Baselines retain their recorded budgets. These are pilot results only.

| Model | System | Strict | Factual | Complete |
|---|---|---:|---:|---:|
| Qwen3 | Revised solver, visual evidence only | 47.0% (94) | 59.5% (119) | 63.5% (127) |
| Qwen3 | B116 visual-only — solver 512 | 48.0% (96) | 55.5% (111) | 72.5% (145) |
| Qwen3 | VisDoM base reader, cached | 48.0% (96) | 61.5% (123) | 65.5% (131) |
| Qwen3 | Revised solver + text response and passages | 49.5% (99) | 59.5% (119) | 66.0% (132) |
| Qwen3.5 | Revised solver + text response and passages | 46.0% (92) | 51.0% (102) | 72.0% (144) |
| Qwen3.5 | Revised solver, visual evidence only | 52.5% (105) | 60.0% (120) | 68.0% (136) |
| Qwen3.5 | B116 visual-only — solver 512 | 53.5% (107) | 57.5% (115) | 76.0% (152) |
| Qwen3.5 | VisDoM B47 reader, cached | 55.5% (111) | 62.0% (124) | 72.0% (144) |

Increasing the output limit reduces Qwen3.5 text-arm truncations from 75/200 to 17/200, but strict correctness remains below original B116. This candidate is not promoted to full-benchmark evaluation. Details and the separate 192-token ablation: `experiments/b123_supported_preservation/RESULTS_solver512.md` and `RESULTS.md`.

### Exact B108 solver swap: matched 200-question development pilot

This comparison changes only the final solver system prompt. Both arms use the exact cached B108 base direct draft, visual grounding note and shared-SEARCH textual grounding note; their user-message hashes match for every question. Both final solvers have a 512-token limit and thinking off. The preserving solver uses one common B116-style policy across both model families, with supplementary text permitted for explicitly supported missing facts. VisDoM baselines retain their recorded budgets. These are pilot scores, not full-benchmark results.

| Model | System | Strict | Factual | Complete | Average |
|---|---|---:|---:|---:|---:|
| Qwen3 | VisDoM base reader, cached | 48.0% (96) | 61.5% (123) | 65.5% (131) | 58.33% |
| Qwen3 | B116 visual-only — solver 512 | 48.0% (96) | 55.5% (111) | 72.5% (145) | 58.67% |
| Qwen3 | B108 — text 384 / solver 512 | 50.0% (100) | 60.0% (120) | 68.0% (136) | 59.33% |
| Qwen3 | B108 + preserving solver — text 384 / solver 512 | 49.5% (99) | 56.5% (113) | 74.0% (148) | **60.00%** |
| Qwen3.5 | B108 — text 384 / solver 512 | 49.5% (99) | 59.0% (118) | 65.0% (130) | 57.83% |
| Qwen3.5 | B108 + preserving solver — text 384 / solver 512 | 50.5% (101) | 55.5% (111) | 76.0% (152) | 60.67% |
| Qwen3.5 | B116 visual-only — solver 512 | 53.5% (107) | 57.5% (115) | 76.0% (152) | 62.33% |
| Qwen3.5 | VisDoM B47 reader, cached | 55.5% (111) | 62.0% (124) | 72.0% (144) | **63.17%** |

Relative to the original 512-token B108 solver, preservation repairs 14 strict errors and harms 15 Qwen3 answers; for Qwen3.5 it repairs 17 and harms 15. Factual correctness falls by seven answers in each family, while completeness rises by 12 and 22 answers. There are no strict-judge disagreements among identical original/preserving answers (55 Qwen3 pairs and 13 Qwen3.5 pairs). The solver swap therefore does not demonstrate a shared strict-correctness improvement and is not promoted to a full-benchmark run. Detailed scores and audit: `experiments/b124_b108_preserving_solver/RESULTS.md` and `RESULTS.json`.

### Other full-benchmark comparison notes

B115 uses VisDoM-B47 as candidate A and the B82-planned B47 visual/text path as candidate B, followed by one short Qwen3.5-2B conservative selector call. Its selector prompt was chosen on a stratified 150-question diagnostic panel from this benchmark. It beats VisDoM-B47 on the full set and separately on strict correctness for the original 1,514 and new 757 portions, but on the remaining 2,121 questions after excluding that panel it is 1 strict judgment below VisDoM (1060 versus 1061). Treat B115 as a confirmed full-benchmark improvement requiring external-benchmark validation, not as an untouched-test-set result.

Retrieval audit passed for all 757 newly added questions: 757/757 have five pages, 747/757 place the target document at rank 1, and 711/757 have a target-document majority in the top five. On these questions, frozen B98 routed Qwen3 45 times to B82 and 712 times to B47; it routed Qwen3.5 748 times to B82 and 9 times to B47. No VisDoMBench evaluation record or judgment trained or calibrated B98.

The VisDoM rows use one identical answer instruction for all five datasets, the exact same ColQwen top-five page paths, order, and 1,003,520-pixel visual cap as the other rows. They additionally run the released BM25 top-five textual route and released answer-fusion prompt. Thus, their visual evidence is controlled; their extra input is textual evidence.

Full artifacts: `experiments/b102_full_visdombench_2271/RESULTS.md`, `experiments/b102_full_visdombench_2271/RESULTS.json`, `experiments/b106_visdom_generic_prompt_2271/RESULTS.md`, `experiments/b108_visual_priority_b82_vt_q3_2271/RESULTS.md`, `experiments/b108_visual_priority_b82_vt_q35_2271/RESULTS.md`, `experiments/b108_trained_b82_vt_q3_2271/RESULTS.md`, `experiments/b108_trained_b82_vt_q35_2271/RESULTS.md`, `experiments/b109_visdom_b47_generic_2271/RESULTS.md`, `experiments/b112_planned_b47_vt_2271/RESULTS.md`, `experiments/b114_conservative_candidate_selector/evaluation/q35/RESULTS.md`, `experiments/b115_visdom_planned_selector/evaluation/q35/RESULTS.md`, and `experiments/b116_simple_preserving_solver/full/q35/RESULTS.md`.

---

## Original 1,514-question evaluation

All rows use 1,514 questions and the Qwen3.5-27B judge. Different frameworks are identified explicitly; prompt-only agent results are not direct-model results.

## Main matched-router comparison

All results below reuse the same frozen per-question B47 and B82 judgments on the complete 1,514-question evaluation set. Rows are grouped by identical router training and calibration procedure so Qwen3 and Qwen3.5 are compared fairly.

### B89 learned router: same single-split procedure

Both models use the same BGE-plus-taxonomy outcome-classifier architecture and the same single train/validation threshold-selection procedure.

| Model family | B82 routes | Strict | Factual | Complete |
|---|---:|---:|---:|---:|
| Qwen3-2B | 810 | 43.99% (666) | 53.04% (803) | 71.40% (1081) |
| Qwen3.5-2B | 1185 | **50.33% (762)** | **57.99% (878)** | **74.24% (1124)** |

### B89 learned router: same grouped-CV procedure

Both models use five document-grouped folds to select the routing threshold. The final 1,514 labels are excluded from fitting and threshold selection.

| Model family | B82 routes | Strict | Factual | Complete |
|---|---:|---:|---:|---:|
| Qwen3-2B | 69 | 44.58% (675) | 52.91% (801) | 72.32% (1095) |
| Qwen3.5-2B | 55 | 47.09% (713) | 53.04% (803) | **74.57% (1129)** |

### B98 deployable 2B candidate router

Both families use the same candidate-aware 2B selector design. The selector compares the B47 and B82 answers using the question, predicted taxonomy, and B82 evidence/location notes. Qwen3.5-27B labels only training-side comparisons; it is absent at runtime. Official evaluation examples and judgments are excluded from fitting and threshold selection.

| Model family | Default route | Alternate routes | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|
| Qwen3-2B | B47 | 86 to B82 | **44.25% (670)** | **53.04% (803)** | 71.73% (1086) |
| Qwen3-2B, prompt candidate | B47 | 69 to prompt B82 | **45.11% (683)** | **53.30% (807)** | **72.46% (1097)** |
| Qwen3.5-2B | B82 | 30 to B47 | **50.92% (771)** | **59.05% (894)** | **72.85% (1103)** |
| Qwen3.5-2B, prompt candidate | prompt B82 | 64 to B47 | **43.53% (659)** | **54.89% (831)** | **53.76% (814)** |

### B100/B101 balanced-training selectors transferred without recalibration

These selectors and their thresholds were fitted only on the separate balanced training split, then frozen and applied to the original 1,514 questions. B101 selects between Qwen3 B47 and trained B82; B100 selects between Qwen3.5 base and trained B82.

| Model family | Candidate pair | B82 routes | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|
| Qwen3-2B | B47/B82 | 1,408 | **43.20% (654)** | **52.25% (791)** | **70.74% (1071)** |
| Qwen3.5-2B | base/B82 | 389 | **49.74% (753)** | **57.20% (866)** | **71.60% (1084)** |

### Interpretation

- The matched single-split experiment strongly favors Qwen3.5 because its B82 route is broadly effective.
- The matched grouped-CV experiment becomes conservative for both models: it helps Qwen3 but severely under-routes Qwen3.5.

## Inference time-cost comparison

The call counts below are exact for the deployed frameworks. They are a more reliable comparison than elapsed job time because the completed evaluations used different batching, concurrency, and cluster conditions. One B82 execution consists of `direct + search + locate + ground + solve`. The direct call can run alongside the planning branch, giving a minimum dependency depth of four 2B stages. B98 reuses B82's direct draft as its B47 candidate and adds one short, one-token text-selector call.

| System | Route frequency on 1,514 | Expected 2B calls/question | Minimum sequential 2B stages | 27B runtime call | Relative runtime cost |
|---|---:|---:|---:|---:|---|
| B47 direct | B47 on all questions | 1.00 | 1 | No | Lowest; baseline |
| B89 single-split, Qwen3 | 810 B82; 704 B47 | 3.14 | 1 or 4 | No | Medium |
| B89 single-split, Qwen3.5 | 1,185 B82; 329 B47 | 4.13 | 1 or 4 | No | Medium-high |
| B82 on every question | 1,514 B82 | 5.00 | 4 | No | High |
| **B98 candidate selector** | Both candidates on every question | **6.00** | **5** | **No** | **B82 cost plus one short 2B selector call** |

`Expected 2B calls/question = 1 + 4 × fraction routed to B82` for routers that choose the route before generation. B98 must generate both candidates before selecting, so it cannot use that saving in its current form. Controlled mean and percentile latency remain unmeasured.

### Prompt roles routed by the taxonomy classifier

This requested variant uses the unadapted model's direct answer by default and the prompt-only search-locate-ground-solve answer when the B88 predicted taxonomy marks the question specialist-eligible. It does not use the B83 guard or adapters. The classifier selects the prompt-role branch for 222 questions in each family.

| Model family | Prompt-role routes | EM | Word F1 | Strict | Factual | Complete |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-2B | 222 | 7.20% (109) | 22.16% | 37.45% (567) | 46.10% (698) | 62.09% (940) |
| Qwen3.5-2B | 222 | 5.28% (80) | 19.39% | **40.82% (618)** | **50.40% (763)** | 58.92% (892) |

Rows are in ascending order of strict judged correctness.

| Rank | System | Model | Framework | EM | Word F1 | Strict | Factual | Complete |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | Q35 dual-evidence fusion | Qwen3.5-2B | Prompt visual/text/fusion | 6.41% (97) | 22.75% | 26.88% (407) | 37.38% (566) | 44.19% (669) |
| 2 | Qwen3 base visual direct | Qwen3-VL-2B | Direct, no adapter | 4.10% (62) | 19.00% | 36.53% (553) | 45.84% (694) | 60.57% (917) |
| 3 | **Prompt roles + B88 taxonomy router, Qwen3** | **Qwen3-VL-2B** | **Direct default; taxonomy-routed prompt roles; no B83 guard** | **7.20% (109)** | **22.16%** | **37.45% (567)** | **46.10% (698)** | **62.09% (940)** |
| 4 | B80 original | Qwen3-VL-2B | Dual evidence + 2B reasoner | 18.63% (282) | 38.64% | 39.10% (592) | 50.40% (763) | 63.21% (957) |
| 5 | Qwen3.5 base visual direct | Qwen3.5-2B | Direct, no adapter | 1.98% (30) | 16.30% | 40.29% (610) | 49.93% (756) | 59.58% (902) |
| 6 | Trained B82, Qwen3 | Qwen3-VL-2B + B82 adapters | B82 modular route on every question | 18.56% (281) | 40.58% | 40.75% (617) | 50.46% (764) | 66.78% (1011) |
| 7 | **Prompt roles + B88 taxonomy router, Qwen3.5** | **Qwen3.5-2B** | **Direct default; taxonomy-routed prompt roles; no B83 guard** | **5.28% (80)** | **19.39%** | **40.82% (618)** | **50.40% (763)** | **58.92% (892)** |
| 8 | B80 14B reasoner | Qwen3-14B | Dual evidence + 14B reasoner | 0.20% (3) | 22.23% | 41.15% (623) | 47.82% (724) | 65.79% (996) |
| 9 | Prompt-only B82, Qwen3 | Qwen3-VL-2B | One base model; B82 on every question | 18.10% (274) | 36.98% | 41.48% (628) | 50.07% (758) | 61.62% (933) |
| 10 | Prompt-only B82, Qwen3.5 | Qwen3.5-2B | One base model; B82 on every question | 21.20% (321) | 36.20% | 41.94% (635) | 53.70% (813) | 51.25% (776) |
| 11 | **B116 visual-only: direct base + trained B82, Qwen3 — solver 192** | Qwen3-VL-2B | Direct base; trained SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **42.73% (647)** | **49.74% (753)** | **72.79% (1102)** |
| 12 | **B116 visual-only: direct B47 + trained B82, Qwen3 — solver 192** | Qwen3-VL-2B | Direct B47; trained SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **42.87% (649)** | **50.79% (769)** | **73.84% (1118)** |
| 13 | **B101 balanced-training selector, Qwen3** | **Qwen3-VL-2B + B47/B82** | **Frozen balanced-training selector; 1,408 B82 routes** | — | — | **43.20% (654)** | **52.25% (791)** | **70.74% (1071)** |
| 14 | B40 | Qwen3-VL-2B | Trained B40 | 20.15% (305) | 43.41% | 43.59% (660) | 52.97% (802) | 71.73% (1086) |
| 15 | **B116 visual-only: direct base + trained B82, Qwen3.5 — solver 192** | Qwen3.5-2B | Direct base; trained SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **43.86% (664)** | **60.17% (911)** | **63.94% (968)** |
| 16 | **B89 single-split learned router, Qwen3** | **Qwen3-VL-2B + B47/B82** | **Learned router; 810 questions routed to B82** | — | — | **43.99% (666)** | **53.04% (803)** | **71.40% (1081)** |
| 17 | B47 | Qwen3-VL-2B | Trained B47 | 20.54% (311) | 44.02% | 44.06% (667) | 52.71% (798) | 72.13% (1092) |
| 18 | Q35-B40 initial port | Qwen3.5-2B | Trained B40, legacy targets | 9.51% (144) | 26.75% | 44.12% (668) | 50.00% (757) | 67.83% (1027) |
| 19 | **B98 candidate router, Qwen3** | **Qwen3-VL-2B + B47/B82 + 2B selector** | **B47 default; 86 high-confidence B82 routes; no 27B runtime** | — | — | **44.25% (670)** | **53.04% (803)** | **71.73% (1086)** |
| 20 | Q35-B47 initial port | Qwen3.5-2B | Trained B47, 0.5 interpolation | 11.76% (178) | 29.97% | 44.45% (673) | 50.73% (768) | 69.75% (1056) |
| 21 | **B98 B47/prompt-B82 selector, Qwen3** | **Qwen3-VL-2B + B47/prompt B82 + 2B selector** | **B47 default; 69 prompt-B82 routes; no 27B runtime** | **21.27% (322)** | **44.75%** | **45.11% (683)** | **53.30% (807)** | **72.46% (1097)** |
| 22 | **B108 all-B47, shared-SEARCH visual-priority, Qwen3 — text 384 / solver 384** | Qwen3-VL-2B | B47 direct/SEARCH/LOCATE/visual GROUND/text GROUND/SOLVE; no B82 adapters | — | — | **45.24% (685)** | **52.84% (800)** | **75.56% (1144)** |
| 23 | **B116 visual-only: direct B47 + base B82, Qwen3 — solver 192** | Qwen3-VL-2B | Direct B47; base SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **46.17% (699)** | **52.38% (793)** | **77.48% (1173)** |
| 24 | **Optimized Q35-B47 raw** | **Qwen3.5-2B** | **Trained B47, full DeltaNet targets, no interpolation** | **13.87% (210)** | **33.08%** | **46.37% (702)** | **52.38% (793)** | **74.44% (1127)** |
| 25 | **B116 visual-only: direct B47 + trained B82, Qwen3.5 — solver 192** | Qwen3.5-2B | Direct B47; trained SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **46.37% (702)** | **56.74% (859)** | **72.32% (1095)** |
| 26 | B116 visual-only — solver 512, Qwen3 | Qwen3-VL-2B | Base checkpoint; solver 512; no adapters | — | — | 46.37% (702) | 50.99% (772) | 77.81% (1178) |
| 27 | B116 + draft-aware text — text 512 / solver 512, Qwen3 | Qwen3-VL-2B | Base checkpoint; solver 512; no adapters | — | — | 46.57% (705) | 50.46% (764) | 78.07% (1182) |
| 28 | B116 + text — text 384 / solver 512, Qwen3 | Qwen3-VL-2B | Base checkpoint; solver 512; no adapters | — | — | 47.23% (715) | 51.72% (783) | 82.43% (1248) |
| 29 | **B108 all-B47, shared-SEARCH visual-priority, Qwen3.5 — text 384 / solver 384** | Qwen3.5-2B | B47 direct/SEARCH/LOCATE/visual GROUND/text GROUND/SOLVE; no B82 adapters | — | — | **48.68% (737)** | **55.68% (843)** | **75.17% (1138)** |
| 30 | **B116 visual-only: direct B47 + base B82, Qwen3.5 — solver 192** | Qwen3.5-2B | Direct B47; base SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **49.67% (752)** | **55.35% (838)** | **82.17% (1244)** |
| 31 | **B100 balanced-training selector, Qwen3.5** | **Qwen3.5-2B + base/B82** | **Frozen balanced-training selector; 389 B82 routes** | — | — | **49.74% (753)** | **57.20% (866)** | **71.60% (1084)** |
| 32 | **B89 single-split learned router, Qwen3.5** | **Qwen3.5-2B + Q35 B47/B82** | **Learned router; 1185 questions routed to B82** | — | — | **50.33% (762)** | **57.99% (878)** | **74.24% (1124)** |
| 33 | **Trained B82, Qwen3.5** | **Qwen3.5-2B + Q35 specialists** | **B82 modular route on every question** | **21.27% (322)** | **44.43%** | **50.59% (766)** | **58.85% (891)** | **72.39% (1096)** |
| 34 | **B98 candidate router, Qwen3.5** | **Qwen3.5-2B + Q35 B47/B82 + 2B selector** | **B82 default; 30 high-confidence B47 routes; no 27B runtime** | — | — | **50.92% (771)** | **59.05% (894)** | **72.85% (1103)** |
| 35 | B116 + text — text 384 / solver 512, Qwen3.5 | Qwen3.5-2B | Base checkpoint; solver 512; no adapters | — | — | 52.77% (799) | 58.06% (879) | 80.65% (1221) |
| 36 | B116 + draft-aware text — text 512 / solver 512, Qwen3.5 | Qwen3.5-2B | Base checkpoint; solver 512; no adapters | — | — | 53.04% (803) | 58.65% (888) | 80.71% (1222) |
| 37 | B116 visual-only — solver 512, Qwen3.5 | Qwen3.5-2B | Base checkpoint; solver 512; no adapters | — | — | 54.10% (819) | 59.18% (896) | 81.90% (1240) |

## Qwen3-2B results only

Ascending order of strict correctness on the same 1,514-question evaluation set.

| Rank | System | Framework | EM | Word F1 | Strict | Factual | Complete |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Qwen3 base visual direct | Direct, no adapter | 4.10% (62) | 19.00% | 36.53% (553) | 45.84% (694) | 60.57% (917) |
| 2 | **Prompt roles + B88 taxonomy router** | **Direct default; taxonomy-routed prompt roles; no B83 guard** | **7.20% (109)** | **22.16%** | **37.45% (567)** | **46.10% (698)** | **62.09% (940)** |
| 3 | B80 original | Dual evidence + Qwen3-2B reasoner | 18.63% (282) | 38.64% | 39.10% (592) | 50.40% (763) | 63.21% (957) |
| 4 | Trained B82 | B82 modular route on every question | 18.56% (281) | 40.58% | 40.75% (617) | 50.46% (764) | 66.78% (1011) |
| 5 | Prompt-only B82 | One base model; B82 prompts on every question | 18.10% (274) | 36.98% | 41.48% (628) | 50.07% (758) | 61.62% (933) |
| 6 | **B116 visual-only: direct base + trained B82 — solver 192** | Direct base; trained SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **42.73% (647)** | **49.74% (753)** | **72.79% (1102)** |
| 7 | **B116 visual-only: direct B47 + trained B82 — solver 192** | Direct B47; trained SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **42.87% (649)** | **50.79% (769)** | **73.84% (1118)** |
| 8 | **B101 balanced-training selector** | **Frozen B47/B82 selector; 1,408 B82 routes** | — | — | **43.20% (654)** | **52.25% (791)** | **70.74% (1071)** |
| 9 | B40 | Trained B40 | 20.15% (305) | 43.41% | 43.59% (660) | 52.97% (802) | 71.73% (1086) |
| 10 | **B89 single-split learned router** | **Learned B47/B82 router; 810 B82 routes** | — | — | **43.99% (666)** | **53.04% (803)** | **71.40% (1081)** |
| 11 | B47 | Trained B47 | 20.54% (311) | 44.02% | 44.06% (667) | 52.71% (798) | 72.13% (1092) |
| 12 | **B98 candidate router** | **B47 default; 86 B82 routes; 2B selector; no 27B runtime** | — | — | **44.25% (670)** | **53.04% (803)** | **71.73% (1086)** |
| 13 | **VisDoM visual+text fusion, B47 reader, shared instruction** | **Matched ColQwen top-five visual input + BM25 top-five text + released fusion prompt using B47** | **10.77% (163)** | **37.11%** | **44.78% (678)** | **52.71% (798)** | **71.60% (1084)** |
| 14 | **B98 B47/prompt-B82 selector** | **B47 default; 69 prompt-B82 routes; frozen 2B selector; no 27B runtime** | **21.27% (322)** | **44.75%** | **45.11% (683)** | **53.30% (807)** | **72.46% (1097)** |
| 15 | **B108 all-B47, shared-SEARCH visual-priority — text 384 / solver 384** | B47 direct/SEARCH/LOCATE/visual GROUND/text GROUND/SOLVE; no B82 adapters | — | — | **45.24% (685)** | **52.84% (800)** | **75.56% (1144)** |
| 16 | **B108 trained-B82 visual-priority shared-SEARCH B82-VT — text 384 / solver 384** | **B82 SEARCH with trained grounding/solve specialists; visual-priority guarded solve** | **19.09% (289)** | **42.35%** | **45.44% (688)** | **51.98% (787)** | **75.03% (1136)** |
| 17 | **B116 visual-only: direct B47 + base B82 — solver 192** | Direct B47; base SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **46.17% (699)** | **52.38% (793)** | **77.48% (1173)** |
| 18 | B116 visual-only — solver 512 | Base checkpoint; solver 512; no adapters | — | — | 46.37% (702) | 50.99% (772) | 77.81% (1178) |
| 19 | B116 + draft-aware text — text 512 / solver 512 | Base checkpoint; solver 512; no adapters | — | — | 46.57% (705) | 50.46% (764) | 78.07% (1182) |
| 20 | **VisDoM visual+text fusion, base reader, shared instruction** | **Matched ColQwen top-five visual input + BM25 top-five text + released fusion prompt** | **11.69% (177)** | **38.21%** | **47.23% (715)** | **54.36% (823)** | **74.17% (1123)** |
| 21 | B116 + text — text 384 / solver 512 | Base checkpoint; solver 512; no adapters | — | — | 47.23% (715) | 51.72% (783) | 82.43% (1248) |
| 22 | **B108 visual-priority shared-SEARCH prompt-only B82-VT — text 384 / solver 384** | **B82 SEARCH drives visual and BM25 routes; visual-priority guarded solve** | **20.54% (311)** | **43.32%** | **48.68% (737)** | **55.35% (838)** | **76.88% (1164)** |

## Qwen3.5-2B results only

Ascending order of strict correctness on the same 1,514-question evaluation set.

| Rank | System | Framework | EM | Word F1 | Strict | Factual | Complete |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Q35 dual-evidence fusion | Prompt visual/text/fusion | 6.41% (97) | 22.75% | 26.88% (407) | 37.38% (566) | 44.19% (669) |
| 2 | Qwen3.5 base visual direct | Direct, no adapter | 1.98% (30) | 16.30% | 40.29% (610) | 49.93% (756) | 59.58% (902) |
| 3 | **Prompt roles + B88 taxonomy router** | **Direct default; taxonomy-routed prompt roles; no B83 guard** | **5.28% (80)** | **19.39%** | **40.82% (618)** | **50.40% (763)** | **58.92% (892)** |
| 4 | Prompt-only B82 | One base model; B82 prompts on every question | 21.20% (321) | 36.20% | 41.94% (635) | 53.70% (813) | 51.25% (776) |
| 5 | **B98 B47/prompt-B82 selector** | **Prompt B82 default; frozen Q35 selector sends 64 questions to B47** | **21.07% (319)** | **36.83%** | **43.53% (659)** | **54.89% (831)** | **53.76% (814)** |
| 6 | **B116 visual-only: direct base + trained B82 — solver 192** | Direct base; trained SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **43.86% (664)** | **60.17% (911)** | **63.94% (968)** |
| 7 | Q35-B40 initial port | Trained B40, legacy targets | 9.51% (144) | 26.75% | 44.12% (668) | 50.00% (757) | 67.83% (1027) |
| 8 | Q35-B47 initial port | Trained B47, 0.5 interpolation | 11.76% (178) | 29.97% | 44.45% (673) | 50.73% (768) | 69.75% (1056) |
| 9 | Optimized Q35-B47 raw | Full DeltaNet targets, no interpolation | 13.87% (210) | 33.08% | 46.37% (702) | 52.38% (793) | 74.44% (1127) |
| 10 | **B116 visual-only: direct B47 + trained B82 — solver 192** | Direct B47; trained SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **46.37% (702)** | **56.74% (859)** | **72.32% (1095)** |
| 11 | **B108 all-B47, shared-SEARCH visual-priority — text 384 / solver 384** | B47 direct/SEARCH/LOCATE/visual GROUND/text GROUND/SOLVE; no B82 adapters | — | — | **48.68% (737)** | **55.68% (843)** | **75.17% (1138)** |
| 12 | **B116 visual-only: direct B47 + base B82 — solver 192** | Direct B47; base SEARCH/LOCATE/GROUND/SOLVE; preserving prompt | — | — | **49.67% (752)** | **55.35% (838)** | **82.17% (1244)** |
| 13 | **B100 balanced-training selector** | **Frozen base/B82 selector; 389 B82 routes** | — | — | **49.74% (753)** | **57.20% (866)** | **71.60% (1084)** |
| 14 | **VisDoM visual+text fusion, shared instruction** | **Matched ColQwen top-five visual input + BM25 top-five text + released fusion prompt** | **15.52% (235)** | **37.74%** | **50.00% (757)** | **54.89% (831)** | **70.81% (1072)** |
| 15 | **B108 trained-B82 visual-priority shared-SEARCH B82-VT — text 384 / solver 384** | **B82 SEARCH with trained grounding/solve specialists; visual-priority guarded solve** | **19.88% (301)** | **43.05%** | **50.00% (757)** | **57.07% (864)** | **74.24% (1124)** |
| 16 | **B89 single-split learned router** | **Learned B47/B82 router; 1185 B82 routes** | — | — | **50.33% (762)** | **57.99% (878)** | **74.24% (1124)** |
| 17 | Trained B82 | B82 modular route on every question | 21.27% (322) | 44.43% | **50.59% (766)** | **58.85% (891)** | 72.39% (1096) |
| 18 | **B98 candidate router** | **B82 default; 30 B47 routes; 2B selector; no 27B runtime** | — | — | **50.92% (771)** | **59.05% (894)** | **72.85% (1103)** |
| 19 | B116 + text — text 384 / solver 512 | Base checkpoint; solver 512; no adapters | — | — | 52.77% (799) | 58.06% (879) | 80.65% (1221) |
| 20 | B116 + draft-aware text — text 512 / solver 512 | Base checkpoint; solver 512; no adapters | — | — | 53.04% (803) | 58.65% (888) | 80.71% (1222) |
| 21 | **B108 visual-priority shared-SEARCH prompt-only B82-VT — text 384 / solver 384** | **B82 SEARCH drives visual and BM25 routes; visual-priority guarded solve** | **24.64% (373)** | **46.58%** | **53.17% (805)** | **59.51% (901)** | **75.89% (1149)** |
| 22 | **VisDoM visual+text fusion, B47 reader, shared instruction** | **Matched ColQwen top-five visual input + BM25 top-five text + released fusion prompt using B47** | **14.27% (216)** | **39.07%** | **53.63% (812)** | **58.12% (880)** | **79.26% (1200)** |
| 23 | B116 visual-only — solver 512 | Base checkpoint; solver 512; no adapters | — | — | 54.10% (819) | 59.18% (896) | 81.90% (1240) |

## B82 full comparison

These systems run the B82 modular route on all 1,514 questions. B116 reuses prompt-B82's cached direct draft, SEARCH, LOCATE, and GROUND outputs and replaces only the final solver call.

| System | Model | Training | EM | Word F1 | Strict | Factual | Complete |
|---|---|---|---:|---:|---:|---:|---:|
| Trained B82, Qwen3 | Qwen3-VL-2B | B82 task adapters | 18.56% (281) | 40.58% | 40.75% (617) | 50.46% (764) | 66.78% (1011) |
| Prompt-only B82, Qwen3 | Qwen3-VL-2B | None; prompt roles | 18.10% (274) | 36.98% | 41.48% (628) | 50.07% (758) | 61.62% (933) |
| Prompt-only B82, Qwen3.5 | Qwen3.5-2B | None; prompt roles | 21.20% (321) | 36.20% | 41.94% (635) | 53.70% (813) | 51.25% (776) |
| **Trained B82, Qwen3.5** | **Qwen3.5-2B** | **Qwen3.5-specific B82 task adapters** | **21.27% (322)** | **44.43%** | **50.59% (766)** | **58.85% (891)** | **72.39% (1096)** |

### Original prompt-B82 solver versus B116

| Property | Original prompt-B82 | Historical B116 preserving prompt |
|---|---|---|
| Final inputs | Question + direct visual draft + grounded visual note | Same cached inputs |
| Draft preservation | Preserve when the evidence supports it | Preserve by default, including when the evidence is incomplete or ambiguous |
| Correction | A supplied note clearly supports a correction | Evidence must explicitly identify the contradicting entity, value, row, column, or statement |
| Answer coverage | General instruction to answer every part | Explicitly retain entities, values, units, comparisons, and explanations; do not shorten a complete draft |
| Output | May reason before `final_answer: [answer]`; 384-token budget | One `final_answer:` line, no analysis or square brackets; 192-token budget |
| Model and calls | Base Qwen3.5-2B; one final solver call | Same model and call count; no new adapter |

These are prompt instructions, not a mechanical correctness or coverage validator. The evaluated B116 is visual-only; it does not use B47 or the textual route. B116's design used benchmark failure analysis and its 150-question diagnostic panel, as disclosed above.

## Evidence-grounder rows

These outputs are evidence notes rather than final answers, so EM and answer F1 are not applicable.

| Grounder | Input | Strict evidence | Factual evidence | Complete evidence | Usable two-line format |
|---|---|---:|---:|---:|---:|
| B79 visual | Five page images | 41.15% (623) | 61.23% (927) | 49.41% (748) | 86.79% (1314) |
| B79 text | Seven text chunks | 30.91% (468) | 50.46% (764) | 41.48% (628) | 94.12% (1425) |
| Qwen3.5 prompt visual | Five page images | 37.98% (575) | 75.23% (1139) | 43.26% (655) | 90.89% (1376) |
| Qwen3.5 prompt text | Seven text chunks | 32.03% (485) | 57.73% (874) | 37.91% (574) | 94.58% (1432) |

## Frozen paired router comparison

These rows reuse the same existing candidate judgments per question. B98 uses a candidate-aware 2B selector trained without official evaluation records. B83 live routes and evaluation-informed routes remain excluded.

| Family | Route | B82 count | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|
| Qwen3 | **B101 balanced-training B47/B82 selector** | **1408** | **43.20% (654)** | **52.25% (791)** | **70.74% (1071)** |
| Qwen3 | B47 only | 0 | 44.06% (667) | 52.71% (798) | 72.13% (1092) |
| Qwen3 | **B98 candidate-aware 2B selector** | **86** | **44.25% (670)** | **53.04% (803)** | **71.73% (1086)** |
| Qwen3 | **Selected B89 outcome + guard (grouped-CV)** | **69** | **44.58% (675)** | **52.91% (801)** | **72.32% (1095)** |
| Qwen3 | **B98 B47/prompt-B82 selector** | **69** | **45.11% (683)** | **53.30% (807)** | **72.46% (1097)** |
| Qwen3.5 | B47 only | 0 | 46.37% (702) | 52.38% (793) | 74.44% (1127) |
| Qwen3.5 | **B100 balanced-training base/B82 selector** | **389** | **49.74% (753)** | **57.20% (866)** | **71.60% (1084)** |
| Qwen3.5 | **Selected B89 outcome + guard** | **1185** | **50.33% (762)** | **57.99% (878)** | **74.24% (1124)** |
| Qwen3.5 | **B98 candidate-aware 2B selector** | **1484** | **50.92% (771)** | **59.05% (894)** | **72.85% (1103)** |

## Comparability notes

- B40, B47, Q35-B40, and Q35-B47 are direct answer systems under the same B40/B47 evaluation framework.
- B82 and B83 invoke multiple stages and have greater inference cost.
- Prompt-role + B88 rows use unadapted models and the evaluation-informed B88 taxonomy route without the B83 guard.
- B79 and Qwen3.5 evidence rows evaluate evidence descriptions, not final answers.
- B81 has only pilot evaluations, so it is omitted from this full 1,514-example table.

## Sources

- `eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/complete1514/metrics.json`
- `eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/complete1514/*_metrics.json`
- `eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/QWEN35_2B_DUAL_EVIDENCE_RESULTS.json`
- `training_packets/qwen35_b40_b47_replication_20261022/FULL_COMPARISON_REPORT.json`
- `training_packets/qwen35_b40_b47_optimized_20261022/FULL_OPTIMIZED_EVAL_REPORT.json`
- `experiments/b82_modular_agent/DEPLOYMENT.json`
- `experiments/b83_guarded_router/DEPLOYMENT.json`
- `experiments/b84_no_adapter_b83/RESULTS.json`
- `experiments/b83_qwen35_2b_live_router/FULL_EVAL_REPORT.json`
- `experiments/b85_b82_qwen3_qwen35_comparison/RESULTS.json`
- `experiments/b90_prompt_taxonomy_router/RESULTS.json`
- `experiments/b89_outcome_router/FINAL_DEPLOYMENT.json`
- `experiments/b89_outcome_router/REPORT.md`
- `experiments/b98_final_2b_candidate_router/evaluation/RESULTS.json`
- `experiments/b100_q35_base_b82_selector/RESULTS.json`
- `experiments/b101_q3_b47_b82_selector/RESULTS.json`
- `experiments/b100_q35_base_b82_selector/OLD1514_RESULTS.json`
- `experiments/b101_q3_b47_b82_selector/OLD1514_RESULTS.json`
- `experiments/b103_q3_b47_prompt_b82_selector/RESULTS.json`


---

# Balanced 1,500 held-out evaluation

Taxonomy router frozen from the separate 1,500-example training split. Selected method: `derived_from_predicted_taxonomy`.

| Family | System | B82 routes | EM | Word F1 | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-2B | Base model | 0 | 4.60% | 27.54% | 42.80% (642) | 53.93% (809) | 66.27% (994) |
| Qwen3-2B | B47 | 0 | 21.40% | 55.24% | 45.27% (679) | 50.13% (752) | 79.00% (1185) |
| Qwen3-2B | Prompt-only B82 | 1500 | 16.07% | 36.68% | 41.80% (627) | 55.53% (833) | 59.40% (891) |
| Qwen3-2B | Trained B82 | 1500 | 22.87% | 54.97% | 48.73% (731) | 55.40% (831) | 76.07% (1141) |
| Qwen3-2B | Trained B82 + B98 selector | 95 | 22.20% | 55.94% | 46.67% (700) | 51.60% (774) | 79.20% (1188) |
| Qwen3-2B | Trained B82 + new taxonomy router | 750 | 22.73% | 55.94% | 48.33% (725) | 53.73% (806) | 79.07% (1186) |
| Qwen3-2B | **B101 learned B47/B82 answer selector** | **1425** | — | — | **50.67% (760)** | **56.93% (854)** | **78.13% (1172)** |
| Qwen3.5-2B | Base model | 0 | 0.60% | 24.17% | 57.53% (863) | 67.27% (1009) | 77.20% (1158) |
| Qwen3.5-2B | B47 | 0 | 7.80% | 37.93% | 54.00% (810) | 61.33% (920) | 80.00% (1200) |
| Qwen3.5-2B | Prompt-only B82 | 1500 | 22.80% | 39.52% | 42.93% (644) | 61.27% (919) | 52.73% (791) |
| Qwen3.5-2B | Trained B82 | 1500 | 20.07% | 51.09% | 55.53% (833) | 66.73% (1001) | 74.60% (1119) |
| Qwen3.5-2B | Trained B82 + B98 selector | 1415 | 17.80% | 48.98% | 56.27% (844) | 67.27% (1009) | 75.53% (1133) |
| Qwen3.5-2B | Trained B82 + new taxonomy router | 773 | 11.73% | 42.01% | 54.13% (812) | 64.80% (972) | 75.93% (1139) |
| Qwen3.5-2B | **B100 learned base/B82 answer selector** | **388** | — | — | **63.13% (947)** | **70.27% (1054)** | **82.40% (1236)** |

### B100 base/B82 selector

B100 was fitted only on the separate balanced training split. The Qwen3.5-27B teacher labeled training-side base and B82 answers; the official evaluation questions and outcomes were excluded from selector training and threshold calibration. A document-grouped 302-question validation split selected the probability threshold. On evaluation, B100 routed 388 questions to B82, recovering 97 base strict failures while losing 13 base strict successes: a net gain of 84 answers, or **+5.60 strict points over base**. Its 63.13% strict score closes 46.4% of the gap from base (57.53%) to the base/B82 oracle ceiling (69.60%).

### B101 B47/B82 selector

B101 uses the same leakage-free procedure for Qwen3-2B, but selects between B47 and trained B82. It was trained and thresholded only on the separate balanced training split; evaluation questions and outcomes were excluded. On the balanced evaluation it routed 1,425 questions to B82 and 75 to B47, reaching **50.67% strict**, a gain of **+1.93 points / +29 answers over trained B82** and **+5.40 points / +81 answers over B47**.

## Frozen-selector transfer to the original 1,514-question evaluation

These runs apply the selectors and probability thresholds learned exclusively from the separate balanced training split. No original-evaluation question, label, judgment, or outcome was used for fitting or calibration.

| Family | Frozen selector | Candidate routes | Strict | Factual | Complete | Stronger individual candidate | Pair oracle |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-2B | B101 B47/B82 | B82 1,408; B47 106 | **43.20% (654)** | **52.25% (791)** | **70.74% (1071)** | B47: 44.06% (667) | 51.65% (782) |
| Qwen3.5-2B | B100 base/B82 | B82 389; base 1,125 | **49.74% (753)** | **57.20% (866)** | **71.60% (1084)** | trained B82: 50.59% (766) | 60.96% (923) |

The balanced-training selectors transfer without leakage, but neither beats the stronger individual candidate on the older distribution: both lose exactly 13 strict answers (**−0.86 points**). Therefore B100/B101 are successful improvements on the new balanced evaluation, but they are not distribution-invariant selectors across both evaluations.

## Taxonomy classifier held-out accuracy

| Head | Accuracy |
|---|---:|
| planning_structure | 63.47% |
| answer_cardinality | 84.73% |
| terminal_operation | 61.87% |
| question_form | 94.33% |

<!-- B82_STRATIFIED_BEGIN -->
## Results for the categories where planning helps most

For each model family and evaluation set, taxonomy labels are ranked by the strict-correctness gain of **trained B82 over the matching base model**. The **planning-benefit** subset is the union of the top two positive labels; **all other** is its exact complement. This is a descriptive slice of the evaluated outcomes, not a deployable routing rule. Each result table is independently sorted in ascending order of strict correctness. All metrics reuse the frozen per-question Qwen3.5-27B judgments.

## New balanced 1,500-question evaluation

### Qwen3-2B

Top planning-benefit labels: `planning_structure=bridge` (n=375, B82−base +13.33 points); `terminal_operation=comparison_selection` (n=214, B82−base +12.62 points).

### Qwen3-2B — top planning-benefit categories

Subset size: **464 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Base model | 45.04% (209) | 57.54% (267) | 68.97% (320) |
| 2 | Prompt-only B82 | 53.45% (248) | 61.85% (287) | 75.43% (350) |
| 3 | B47 | 55.17% (256) | 58.19% (270) | 87.50% (406) |
| 4 | Trained B82 | 57.76% (268) | 64.01% (297) | 83.62% (388) |

### Qwen3-2B — all other questions

Subset size: **1,036 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Prompt-only B82 | 36.58% (379) | 52.70% (546) | 52.22% (541) |
| 2 | B47 | 40.83% (423) | 46.53% (482) | 75.19% (779) |
| 3 | Base model | 41.80% (433) | 52.32% (542) | 65.06% (674) |
| 4 | Trained B82 | 44.69% (463) | 51.54% (534) | 72.68% (753) |

### Qwen3.5-2B

Top planning-benefit labels: `terminal_operation=retrieval` (n=214, B82−base +7.01 points); `terminal_operation=verification` (n=214, B82−base +4.21 points).

### Qwen3.5-2B — top planning-benefit categories

Subset size: **428 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Base model | 74.30% (318) | 80.37% (344) | 92.29% (395) |
| 2 | Prompt-only B82 | 75.47% (323) | 80.37% (344) | 86.92% (372) |
| 3 | B47 (optimized) | 76.17% (326) | 79.91% (342) | 94.63% (405) |
| 4 | Trained B82 | 79.91% (342) | 83.41% (357) | 93.22% (399) |

### Qwen3.5-2B — all other questions

Subset size: **1,072 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Prompt-only B82 | 29.94% (321) | 53.64% (575) | 39.09% (419) |
| 2 | B47 (optimized) | 45.15% (484) | 53.92% (578) | 74.16% (795) |
| 3 | Trained B82 | 45.80% (491) | 60.07% (644) | 67.16% (720) |
| 4 | Base model | 50.84% (545) | 62.03% (665) | 71.18% (763) |


## Old 1,514-question evaluation

### Qwen3-2B

Top planning-benefit labels: `terminal_operation=comparison_selection` (n=356, B82−base +14.04 points); `planning_structure=compositional` (n=229, B82−base +6.55 points).

### Qwen3-2B — top planning-benefit categories

Subset size: **543 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Base model | 31.86% (173) | 43.65% (237) | 57.27% (311) |
| 2 | Prompt-only B82 | 38.67% (210) | 46.22% (251) | 60.41% (328) |
| 3 | Trained B82 | 42.36% (230) | 48.62% (264) | 73.85% (401) |
| 4 | B47 | 45.30% (246) | 50.83% (276) | 79.01% (429) |

### Qwen3-2B — all other questions

Subset size: **971 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Base model | 39.13% (380) | 47.06% (457) | 62.41% (606) |
| 2 | Trained B82 | 39.86% (387) | 51.49% (500) | 62.82% (610) |
| 3 | Prompt-only B82 | 43.05% (418) | 52.21% (507) | 62.31% (605) |
| 4 | B47 | 43.36% (421) | 53.76% (522) | 68.28% (663) |

### Qwen3.5-2B

Top planning-benefit labels: `terminal_operation=verification` (n=65, B82−base +23.08 points); `terminal_operation=comparison_selection` (n=356, B82−base +20.22 points).

### Qwen3.5-2B — top planning-benefit categories

Subset size: **421 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Base model | 42.99% (181) | 51.31% (216) | 66.51% (280) |
| 2 | Prompt-only B82 | 49.41% (208) | 55.11% (232) | 61.28% (258) |
| 3 | B47 (optimized) | 52.97% (223) | 55.82% (235) | 81.24% (342) |
| 4 | Trained B82 | 63.66% (268) | 67.22% (283) | 81.95% (345) |

### Qwen3.5-2B — all other questions

Subset size: **1,093 questions**.

| Rank | System | Strict | Factual | Complete |
| ---: | --- | ---: | ---: | ---: |
| 1 | Prompt-only B82 | 39.07% (427) | 53.16% (581) | 47.39% (518) |
| 2 | Base model | 39.25% (429) | 49.41% (540) | 56.91% (622) |
| 3 | B47 (optimized) | 43.82% (479) | 51.05% (558) | 71.82% (785) |
| 4 | Trained B82 | 45.56% (498) | 55.63% (608) | 68.71% (751) |
<!-- B82_STRATIFIED_END -->

---

# Consolidated taxonomy-group findings

| Group | Evaluation | Family | Taxonomy categories | Questions | Strict: base → best (Δ) | Best strict system | Lowest strict system | Best factual system | Best complete system |
|---|---|---|---|---:|---:|---|---|---|---|
| **Planning** | Synthetic | Qwen3 | Bridge ∪ comparison/selection | 464 | 45.04% → 57.76% (**+12.72 pp**) | Trained B82: 57.76% | Base: 45.04% | Trained B82: 64.01% | B47 (SFT): 87.50% |
| **Planning** | Synthetic | Qwen3.5 | Retrieval ∪ verification | 428 | 74.30% → 79.91% (**+5.61 pp**) | Trained B82: 79.91% | Base: 74.30% | Trained B82: 83.41% | B47 (SFT): 94.63% |
| **Planning** | Original | Qwen3 | Comparison/selection ∪ compositional | 543 | 31.86% → 45.30% (**+13.44 pp**) | B47 (SFT): 45.30% | Base: 31.86% | B47 (SFT): 50.83% | B47 (SFT): 79.01% |
| **Planning** | Original | Qwen3.5 | Verification ∪ comparison/selection | 421 | 42.99% → 63.66% (**+20.67 pp**) | Trained B82: 63.66% | Base: 42.99% | Trained B82: 67.22% | Trained B82: 81.95% |
| **Other** | Synthetic | Qwen3 | Complement of planning categories | 1,036 | 41.80% → 44.69% (**+2.89 pp**) | Trained B82: 44.69% | Prompt-only B82: 36.58% | Prompt-only B82: 52.70% | B47 (SFT): 75.19% |
| **Other** | Synthetic | Qwen3.5 | Complement of planning categories | 1,072 | 50.84% → 50.84% (**0.00 pp**) | Base: 50.84% | Prompt-only B82: 29.94% | Base: 62.03% | B47 (SFT): 74.16% |
| **Other** | Original | Qwen3 | Complement of planning categories | 971 | 39.13% → 43.36% (**+4.23 pp**) | B47 (SFT): 43.36% | Base: 39.13% | B47 (SFT): 53.76% | B47 (SFT): 68.28% |
| **Other** | Original | Qwen3.5 | Complement of planning categories | 1,093 | 39.25% → 45.56% (**+6.31 pp**) | Trained B82: 45.56% | Prompt-only B82: 39.07% | Trained B82: 55.63% | B47 (SFT): 71.82% |

*Δ denotes the strict-accuracy difference between the best system and the base, in percentage points. Synthetic refers to the balanced 1,500-question evaluation; Original refers to the 1,514-question evaluation. The category pairs are unions, so overlapping questions are counted once.*

## Takeaways

- **Planning categories provide the largest gains.** The best systems improve strict accuracy by **5.61–20.67 points**, compared with **0–6.31 points** on other questions.
- **Trained B82 is strongest for planning-sensitive correctness.** It achieves the best strict and factual scores in three of the four planning comparisons.
- **B47 SFT is the strongest Qwen3 system on the original planning subset**, beating the base by **13.44 points**.
- **The largest improvement is Qwen3.5 on the original planning subset:** trained B82 raises strict accuracy from **42.99% to 63.66%**.
- **Planning is not universally beneficial.** For synthetic Qwen3.5 questions outside the planning categories, the base remains the best strict and factual system.
- **B47 SFT is the most reliable system for completeness**, winning seven of the eight comparisons.
- These results support **taxonomy-aware model selection**: trained B82 for planning-sensitive correctness, with B47 SFT or the base used where they perform better.
