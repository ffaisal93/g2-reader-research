# B92 evidence-aware teacher upper bound

## Result

B92 is an offline upper bound showing that evidence-aware arbitration can improve strict
correctness over the strongest single branch for both model families. It is not deployable under
the 2B-only runtime constraint because it adds a Qwen3.5-27B inference call.

| Family | Strongest single branch | B92 routes | Strict | Factual | Complete |
|---|---|---:|---:|---:|---:|
| Qwen3-2B | B47: 44.06% (667) | 91 B82 | **45.05% (682)** | **53.43% (809)** | **72.85% (1103)** |
| Qwen3.5-2B | B82: 50.59% (766) | 527 B47 | **52.38% (793)** | 58.78% (890) | **76.68% (1161)** |

Against the family default, Qwen3 gains 15 strict, 11 factual, and 11 complete decisions.
Qwen3.5 gains 27 strict and 65 complete decisions, with factuality changing by -1.

## General inference procedure

1. Run B47 and B82 for the same question.
2. Predict the question taxonomy using the frozen B88 CPU classifiers.
3. Give Qwen3.5-27B the question, taxonomy, both candidate answers, B82 evidence, and B82
   location note.
4. Ask it to select `direct` or `planned`. The prompt explicitly treats generated evidence as
   untrusted and sends ambiguous cases to the family default.
5. Apply the confidence threshold frozen on training-side records:
   - Qwen3: default B47; switch to B82 at confidence >= 0.70.
   - Qwen3.5: default B82; follow a teacher selection of B47 at confidence >= 0.00.

The method and prompt are shared. The default and threshold are family-specific because B47 and
B82 have different error distributions for Qwen3 and Qwen3.5.

## No evaluation leakage

- Calibration uses 799 training-side B47/B82 pairs per family.
- The 27B teacher receives no reference answer or correctness label during arbitration.
- Thresholds were written to `frozen/THRESHOLDS.json` before evaluation judgments were read.
- Frozen calibration hash: `e0bf64fecfcdf76f9a1a8cf6b3a08aaa3dc8759fed9dd30e0107f1edbe6e0f84`.
- Evaluation judgments are used only to score the already frozen decisions.

## Cost and limitation

B92 runs both B47 and B82 and adds one Qwen3.5-27B text-only arbitration call. It establishes that
the two systems' strengths can be combined by a general semantic selector, but it is slower and
more expensive than a lightweight router. Qwen3.5 factuality is one decision below all-B82 even
though strict correctness and completeness improve substantially.

The next deployment optimization is to distill these reference-free teacher arbitration decisions
on training-side and newly generated grounded questions into a small candidate-aware router. The
complete1514 B92 outputs must remain evaluation-only and must not be used for that distillation.

## Artifacts

- `frozen/THRESHOLDS.json`: immutable training-only calibration.
- `train/qwen3`, `train/qwen35`: reference-free teacher decisions on training-side candidates.
- `eval/qwen3`, `eval/qwen35`: reference-free teacher decisions on complete1514 candidates.
- `evaluation/RESULTS.json`: independently judged final metrics.
- `logs`: Slurm, client, and vLLM logs; all stored on scratch.
