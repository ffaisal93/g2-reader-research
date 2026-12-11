# Restored DR-VT comparison in the native SCOPE setup

All2,271 questions per model. The original missing-only DR-VT algorithm uses the cached native visual draft/SEARCH/LOCATE/GROUND, original SEARCH-based dataset-local BM25 top5, original text grounding512 and original preserving solver512. These are native-HF BF16/SDPA measurements, not a replacement for the historical vLLM paper scores. Source metadata, prompts, and old scores are preserved. No full-service latency is inferred from reuse of cached stages.

## q3

| System | Strict | Factual | Complete | Avg3 |
|---|---:|---:|---:|---:|
| DR-V native rerun | 42.71% | 50.37% | 70.85% | 54.65% |
| Matched VisDoM (fusion1000) | 44.69% | 56.89% | 63.94% | 55.17% |
| DR-VT native rerun | 46.01% | 52.49% | 76.13% | 58.21% |
| SCOPE | 47.64% | 54.82% | 74.86% | 59.11% |

Diagnostic strict counts: fusion correct while every J/T/R candidate is wrong: 120; an actually observed correct candidate exists but SCOPE chooses incorrectly: 196; unexecuted refinement would be correct while SCOPE is wrong: 110. Categories can overlap. These are retrospective explanations, not online oracle gates.

## q35

| System | Strict | Factual | Complete | Avg3 |
|---|---:|---:|---:|---:|
| Matched VisDoM (fusion1000) | 45.75% | 52.71% | 63.76% | 54.07% |
| SCOPE | 50.15% | 57.33% | 76.79% | 61.43% |
| DR-VT native rerun | 50.95% | 57.64% | 75.83% | 61.47% |
| DR-V native rerun | 51.48% | 57.86% | 76.57% | 61.97% |

Diagnostic strict counts: fusion correct while every J/T/R candidate is wrong: 183; an actually observed correct candidate exists but SCOPE chooses incorrectly: 135; unexecuted refinement would be correct while SCOPE is wrong: 116. Categories can overlap. These are retrospective explanations, not online oracle gates.

## gemma4_e4b

| System | Strict | Factual | Complete | Avg3 |
|---|---:|---:|---:|---:|
| DR-V native rerun | 31.18% | 53.68% | 49.93% | 44.93% |
| DR-VT native rerun | 40.20% | 58.04% | 58.92% | 52.39% |
| SCOPE | 46.85% | 67.20% | 61.91% | 58.65% |
| Matched VisDoM (fusion1000) | 51.56% | 66.31% | 68.16% | 62.01% |

Diagnostic strict counts: fusion correct while every J/T/R candidate is wrong: 245; an actually observed correct candidate exists but SCOPE chooses incorrectly: 104; unexecuted refinement would be correct while SCOPE is wrong: 92. Categories can overlap. These are retrospective explanations, not online oracle gates.

