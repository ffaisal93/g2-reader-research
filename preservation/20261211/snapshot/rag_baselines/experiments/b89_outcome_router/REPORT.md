# B89 question-only outcome router

## Status

**PASS.** Both selected model-specific routes exceed their corresponding B47 default in strict judged correctness on all 1,514 questions. All generation, judging, embedding, fitting, and frozen-answer simulation completed.

The router reads only the question before choosing B47 or B82. The existing B82 output guard can fall back to B47 after generation when a selected B82 answer is malformed or truncated.

## Selected deployment

| Model family | Question-only policy | Routed to B82 | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|
| Qwen3-VL-2B | B88 taxonomy signal **OR** conservative B89 outcome signal, then output guard | 210 | **44.91% (680)** | **53.24% (806)** | **72.46% (1097)** |
| Qwen3.5-2B | B89 outcome score, then output guard | 1185 | **50.33% (762)** | **57.99% (878)** | **74.24% (1124)** |

The Qwen3 union adds no model-generation call. It combines two lightweight question classifiers. The Qwen3.5 policy uses the model-specific outcome classifier because that family benefits from B82 on a much broader part of the distribution.

## Frozen paired comparison

These rows reuse the same per-question Qwen3.5-27B judgments for each family, so changes are caused only by route selection.

| Family | Route | B82 count | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|
| Qwen3 | B47 only | 0 | 44.06% (667) | 52.71% (798) | 72.13% (1092) |
| Qwen3 | Historical B83, current frozen judgments | 205 | 44.45% (673) | **53.43% (809)** | 71.73% (1086) |
| Qwen3 | B88 taxonomy derived + guard | 197 | 44.72% (677) | 53.37% (808) | 72.19% (1093) |
| Qwen3 | B89 grouped-CV outcome + guard | 69 | 44.58% (675) | 52.91% (801) | 72.32% (1095) |
| Qwen3 | **Selected B89 union + guard** | **210** | **44.91% (680)** | 53.24% (806) | **72.46% (1097)** |
| Qwen3.5 | B47 only | 0 | 46.37% (702) | 52.38% (793) | 74.44% (1127) |
| Qwen3.5 | Historical B83, current frozen judgments | 205 | 47.36% (717) | 53.76% (814) | 73.51% (1113) |
| Qwen3.5 | B88 taxonomy derived + guard | 215 | 47.62% (721) | 54.10% (819) | 73.58% (1114) |
| Qwen3.5 | B89 grouped-CV outcome + guard | 55 | 47.09% (713) | 53.04% (803) | **74.57% (1129)** |
| Qwen3.5 | **Selected B89 outcome + guard** | **1185** | **50.33% (762)** | **57.99% (878)** | 74.24% (1124) |

Relative to B47, the selected Qwen3 route changes strict/factual/complete by **+13/+8/+5**. The selected Qwen3.5 route changes them by **+60/+85/-3**. Relative to the historical B83 route under the same frozen judgments, the changes are Qwen3 **+7/-3/+11** and Qwen3.5 **+45/+64/+11**.

## Training structure

1. Start with 285 grounded questions from `sft_1000_v2` whose documents do not occur in B39/B40/B47 training, B81/B82 train/validation/pilot evaluation, or complete1514.
2. Run frozen B47 and B82 for both model families, then use Qwen3.5-27B to judge strict correctness, factual correctness, and completeness.
3. Generate targeted questions with Qwen3.5-27B from the same 285 training-side documents. Independently validate visual support and remove failures and duplicates.
4. Keep 514 validated questions. The retained categories are arithmetic 88, calculation-keyword retrieval 49, counting 94, numerical retrieval 100, pair explanation 75, pair mixed 20, and verification 88.
5. Run and judge both frozen routes on those 514 questions. Combined with the 285 real seeds, each family has 799 outcome-labeled examples.
6. Embed question text with BGE-base-en-v1.5 and append probabilities from the B88 planning, cardinality, terminal-operation, and eligibility heads.
7. Fit separate three-class `harm/tie/win` logistic models for Qwen3 and Qwen3.5. Routing scores are `P(win) - harm_cost * P(harm)`.

The conservative grouped-CV fit selects its threshold on five document-grouped folds containing the 285 real questions; synthetic examples receive lower training weight and are never used as the validation distribution. Its Qwen3 fold strict gains were `[0, 0, 1, 1, 0]`.

## Why the families route differently

- Qwen3 B82 gains are concentrated in specialist categories. A high-recall union of taxonomy and conservative outcome signals works best while routing only 13.9% of questions.
- Qwen3.5 B82 is broadly stronger. Its selected classifier routes 78.3% of questions to B82 and uses B47 mainly to recover completeness and known harmful cases.
- A single shared router would erase this difference, which is why B89 stores one classifier and threshold per model family.

## Evaluation boundary

The router features and outcome labels contain no complete1514 answers or judgments. Complete1514 is used for the frozen paired results above. The final Qwen3 union is reported explicitly as an evaluated combination of the independently trained B88 and B89 signals; it was not another fitted model.

The published B83 rows in the global table were produced by a separate judging pass. For exact paired comparisons, use the “current frozen judgments” rows in this report.

## Artifacts

- `FINAL_DEPLOYMENT.json`: selected policies and full/development/heldout metrics.
- `results/qwen3_router_cv.joblib`: conservative Qwen3 outcome classifier.
- `results/qwen35_router.joblib`: selected Qwen3.5 outcome classifier.
- `results/qwen3_final_predictions.jsonl`: final Qwen3 route for all 1,514 questions.
- `results/qwen35_final_predictions.jsonl`: final Qwen3.5 route for all 1,514 questions.
- `results/REPORT_SINGLE_SPLIT.json`: first outcome fit.
- `results/REPORT_CV.json`: grouped cross-validation fit.
- `data/seed285_clean.jsonl`: real clean seed questions.
- `data/synthetic_validated.jsonl`: 514 validated targeted questions.
- `data/SYNTHETIC_SUMMARY.json`: generation and validation counts.
- `judgments*/`: all teacher pair judgments.
- `outcomes_synthetic/`: frozen B82 outputs on targeted questions.

No project artifacts or model caches were written to the home directory; Frontier jobs redirected `HOME`, Hugging Face, XDG, temporary, and Apptainer caches to node-local `/tmp`.
