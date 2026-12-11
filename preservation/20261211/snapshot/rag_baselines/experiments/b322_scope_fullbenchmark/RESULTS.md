# SCOPE: frozen full-benchmark evaluation

> **Protocol distinction:** These are newly generated native-HF BF16/SDPA controls, not the historical vLLM results used in the paper/slides. The direct text prompt and VisDoM source formatting also differ. Historical Qwen3-VL-2B Avg3 scores remain Visual 47.69, Text 44.12, Fusion 54.95, DR-V 56.03, DR-VT 57.76. The original DR-VT pipeline is absent from this SCOPE control panel. Do not silently replace the historical results or interpret differences as an isolated controller effect.

SCOPE = Source-Conditioned Optional Planning and Exit. Every row uses the same frozen five page bitmaps and original-question top-five global BM25 chunks. Controller weights/thresholds are the verified pilot version, without benchmark fitting. Global text is a disclosed shift from the pilot scoped text. Native HF BF16 SDPA; thinking off.

SCOPE keeps the base QA weights frozen but uses a trained rank8 source-verification LoRA plus learned readouts; it is not a training-free prompting baseline. No27B model runs online.

Strict / factual / complete are the unchanged anonymous offline Qwen3.5-27B rubric; Avg3 is their equal mean. This established suite has already been inspected in earlier research and is not described as a fresh untouched test.

## q3

| System | Strict | Factual | Complete | Avg3 |
|---|---:|---:|---:|---:|
| Text RAG | 36.20% | 44.52% | 61.60% | 47.44% |
| Visual RAG | 36.68% | 49.45% | 58.04% | 48.06% |
| Text proposal (512) | 37.78% | 44.08% | 66.05% | 49.30% |
| Joint image-text draft | 38.66% | 46.85% | 65.30% | 50.27% |
| Draft-Refine visual (B116) | 42.71% | 50.37% | 70.85% | 54.65% |
| VisDoM matched fusion (512) | 44.52% | 56.67% | 63.67% | 54.95% |
| VisDoM matched fusion (1000) | 44.69% | 56.89% | 63.94% | 55.17% |
| Always planned joint-draft reference | 44.61% | 51.39% | 73.10% | 56.36% |
| SCOPE | 47.64% | 54.82% | 74.86% | 59.11% |

Planning executed on 1066/2271 requests. Actual adaptive runtime includes prefix snapshots and all verifier suffixes/readouts. Paired always-planned timing uses the predeclared100-question panel; quality-only cached controls are never passed off as full-service timings.

## q35

| System | Strict | Factual | Complete | Avg3 |
|---|---:|---:|---:|---:|
| VisDoM matched fusion (512) | 33.60% | 42.36% | 45.05% | 40.33% |
| Text RAG | 29.81% | 40.42% | 53.41% | 41.22% |
| Text proposal (512) | 33.03% | 39.28% | 63.06% | 45.12% |
| VisDoM matched fusion (1000) | 45.75% | 52.71% | 63.76% | 54.07% |
| Joint image-text draft | 44.25% | 51.65% | 71.47% | 55.79% |
| Visual RAG | 47.91% | 58.96% | 65.83% | 57.57% |
| Always planned joint-draft reference | 49.23% | 54.34% | 78.51% | 60.69% |
| SCOPE | 50.15% | 57.33% | 76.79% | 61.43% |
| Draft-Refine visual (B116) | 51.48% | 57.86% | 76.57% | 61.97% |

Planning executed on 705/2271 requests. Actual adaptive runtime includes prefix snapshots and all verifier suffixes/readouts. Paired always-planned timing uses the predeclared100-question panel; quality-only cached controls are never passed off as full-service timings.

## gemma4_e4b

| System | Strict | Factual | Complete | Avg3 |
|---|---:|---:|---:|---:|
| VisDoM matched fusion (512) | 33.25% | 48.39% | 41.96% | 41.20% |
| Visual RAG | 29.90% | 50.99% | 49.58% | 43.49% |
| Draft-Refine visual (B116) | 31.18% | 53.68% | 49.93% | 44.93% |
| Text RAG | 35.18% | 59.89% | 48.13% | 47.73% |
| Text proposal (512) | 35.98% | 60.11% | 49.45% | 48.51% |
| Always planned joint-draft reference | 43.77% | 62.66% | 60.77% | 55.73% |
| Joint image-text draft | 45.44% | 64.24% | 62.31% | 57.33% |
| SCOPE | 46.85% | 67.20% | 61.91% | 58.65% |
| VisDoM matched fusion (1000) | 51.56% | 66.31% | 68.16% | 62.01% |

Planning executed on 325/2271 requests. Actual adaptive runtime includes prefix snapshots and all verifier suffixes/readouts. Paired always-planned timing uses the predeclared100-question panel; quality-only cached controls are never passed off as full-service timings.

