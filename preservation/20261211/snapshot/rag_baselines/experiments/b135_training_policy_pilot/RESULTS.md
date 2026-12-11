# Training-only solver-policy pilot

128 questions from balanced training sources: 64 policy-selection and 64 confirmation questions, with separate source documents. Five base models; three policies; identical per-model cached drafts and evidence. All solvers512 tokens. No benchmark outcomes enter policy selection. The OCR/BM25 corpus is pilot-local and differs from the full benchmark retrieval corpus; only slides and SPIQA table-binding sources are represented. Candidate policy design was motivated by earlier benchmark diagnostics; only the per-model selection is training-source-based. These are exploratory diagnostics, not a new full-benchmark result.

Score = mean(Strict, Factual, Complete). Freeze the highest selection-score challenger only if its paired bootstrap95% interval for improvement over preserve is above zero; otherwise retain preserve. Confirmation labels never change this decision.

| Model | Selection winner | Frozen policy | Confirmation best | Frozen confirmation average | Delta vs preserve (pp) | Confirmation interval |
|---|---|---|---|---:|---:|---|
| q3 | evidence_first | preserve | evidence_first | 65.62% | +0.00 | [+0.00, +0.00] |
| q35 | evidence_first | preserve | preserve / evidence_first | 69.27% | +0.00 | [+0.00, +0.00] |
| gemma3_4b | conservative | preserve | evidence_first | 43.23% | +0.00 | [+0.00, +0.00] |
| gemma4_e4b | preserve | preserve | preserve / evidence_first | 59.38% | +0.00 | [+0.00, +0.00] |
| smolvlm2_22b | preserve | preserve | evidence_first | 41.15% | +0.00 | [+0.00, +0.00] |

## q3

| Split | Policy | Strict | Factual | Complete | Average |
|---|---|---:|---:|---:|---:|
| selection | preserve | 51.56% | 54.69% | 78.12% | 61.46% |
| selection | evidence_first | 51.56% | 56.25% | 79.69% | 62.50% |
| selection | conservative | 48.44% | 53.12% | 81.25% | 60.94% |
| confirmation | preserve | 54.69% | 56.25% | 85.94% | 65.62% |
| confirmation | evidence_first | 56.25% | 59.38% | 85.94% | 67.19% |
| confirmation | conservative | 54.69% | 56.25% | 82.81% | 64.58% |

## q35

| Split | Policy | Strict | Factual | Complete | Average |
|---|---|---:|---:|---:|---:|
| selection | preserve | 53.12% | 54.69% | 85.94% | 64.58% |
| selection | evidence_first | 53.12% | 54.69% | 90.62% | 66.15% |
| selection | conservative | 50.00% | 56.25% | 82.81% | 63.02% |
| confirmation | preserve | 59.38% | 64.06% | 84.38% | 69.27% |
| confirmation | evidence_first | 60.94% | 64.06% | 82.81% | 69.27% |
| confirmation | conservative | 57.81% | 64.06% | 79.69% | 67.19% |

## gemma3_4b

| Split | Policy | Strict | Factual | Complete | Average |
|---|---|---:|---:|---:|---:|
| selection | preserve | 31.25% | 35.94% | 60.94% | 42.71% |
| selection | evidence_first | 29.69% | 35.94% | 59.38% | 41.67% |
| selection | conservative | 32.81% | 37.50% | 60.94% | 43.75% |
| confirmation | preserve | 31.25% | 42.19% | 56.25% | 43.23% |
| confirmation | evidence_first | 31.25% | 45.31% | 57.81% | 44.79% |
| confirmation | conservative | 31.25% | 43.75% | 56.25% | 43.75% |

## gemma4_e4b

| Split | Policy | Strict | Factual | Complete | Average |
|---|---|---:|---:|---:|---:|
| selection | preserve | 51.56% | 56.25% | 75.00% | 60.94% |
| selection | evidence_first | 50.00% | 59.38% | 73.44% | 60.94% |
| selection | conservative | 51.56% | 56.25% | 73.44% | 60.42% |
| confirmation | preserve | 48.44% | 54.69% | 75.00% | 59.38% |
| confirmation | evidence_first | 48.44% | 54.69% | 75.00% | 59.38% |
| confirmation | conservative | 46.88% | 51.56% | 71.88% | 56.77% |

## smolvlm2_22b

| Split | Policy | Strict | Factual | Complete | Average |
|---|---|---:|---:|---:|---:|
| selection | preserve | 26.56% | 26.56% | 75.00% | 42.71% |
| selection | evidence_first | 25.00% | 26.56% | 67.19% | 39.58% |
| selection | conservative | 26.56% | 28.12% | 62.50% | 39.06% |
| confirmation | preserve | 31.25% | 35.94% | 56.25% | 41.15% |
| confirmation | evidence_first | 32.81% | 37.50% | 57.81% | 42.71% |
| confirmation | conservative | 31.25% | 37.50% | 56.25% | 41.67% |

## Finding

The expected family rule (preserve for Qwen, evidence-first for Gemma, conservative for SmolVLM) was not confirmed. Qwen3 and Qwen3.5 select evidence-first by point estimate; Gemma3 selects conservative; Gemma4 and SmolVLM select preserve. No challenger clears the pre-set paired selection confidence threshold, so the frozen procedure retains preserve for all five models. On confirmation, evidence-first gains 1.56 percentage points for Qwen3, Gemma3 and SmolVLM and ties preserve for Qwen3.5 and Gemma4; all five paired confidence intervals include zero. No deployment policy was changed. A larger development sample with the deployment retrieval corpus is needed before claiming dependable per-model policy calibration.

