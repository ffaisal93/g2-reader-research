## SCOPE-C: frozen calibrated and compiled policy

SCOPE-C learns an optional expert policy from separate FIT outcomes, selects it on source-held CAL, and executes it as soon as its observations are available. If no new policy passes CAL, it retains SCOPE. No online 27B; QA base weights with a trained source critic. Same learning and promotion procedure for all three checkpoints.

### Native-HF full-suite quality: 2,271 questions per model

| Model | VisDoM Avg3 | DR-V Avg3 | DR-VT Avg3 | SCOPE-C Strict | SCOPE-C Factual | SCOPE-C Complete | SCOPE-C Avg3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | 55.17 | 54.65 | 58.21 | 47.64 | 54.82 | 74.86 | 59.11 |
| Qwen3.5-2B | 54.07 | 61.97 | 61.47 | 51.12 | 58.78 | 76.71 | 62.20 |
| Gemma4-E4B | 62.01 | 44.93 | 52.39 | 53.90 | 68.56 | 69.66 | 64.04 |

**Finding:** SCOPE-C has the highest Avg3 among these fixed baselines for all three models. Qwen3 retains original SCOPE; no new Qwen3 CAL branch passed. Qwen3.5 strict correctness remains below DR-V (51.12 vs 51.48), and completeness falls by 2/2,271 cases relative to SCOPE. This is an Avg3 improvement, not dominance on every metric.

This is frozen transfer on a historically inspected suite, not an untouched test. No benchmark inputs/outcomes fitted or selected the new policy. The native-HF protocol differs from original vLLM paper results; those results remain unchanged. Cached role outputs establish quality only.

### Independent source-held check: 48 questions per model

| Model | VisDoM Avg3 | SCOPE-C Avg3 | GPU work saved vs VisDoM | Wall time saved vs VisDoM |
|---|---:|---:|---:|---:|
| Qwen3-VL-2B | 49.31 | 59.03 | 65.00 | 55.61 |
| Qwen3.5-2B | 56.94 | 62.50 | 72.43 | 66.60 |
| Gemma4-E4B | 58.33 | 58.33 | 17.86 | 18.37 |

Fresh Gemma ties VisDoM Avg3: factuality improves by one answer and completeness loses one. This small cohort contains 32 new native papers in a closed retrieval pool and 16 known-image human ChartQA TRAIN examples; it is not the full retrieval benchmark. Measured GPU work includes all critic and fallback work; cold loading and separately recorded per-input warmup are excluded. It is not energy, throughput or provisioned node-hours. Paired intervals are in the detailed JSON reports.

### Full-benchmark actual paired cost: 20 fixed questions per model

| Model | SCOPE-C mean wall s | VisDoM mean wall s | SCOPE-C mean CUDA s | VisDoM mean CUDA s | CUDA work saved | Wall time saved |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-2B | 22.06 | 28.90 | 25.68 | 45.45 | 43.51 | 23.65 |
| Qwen3.5-2B | 19.82 | 42.41 | 27.17 | 63.32 | 57.09 | 53.26 |
| Gemma4-E4B | 72.01 | 79.91 | 112.15 | 123.42 | 9.13 | 9.89 |

Every compared method is actually executed on the same input, host and two warmed replicas, with counterbalanced order. All attempted critic/cache/fallback work is charged. Per-input component warmup and cold loading are excluded. The cost cohort is a fixed20-question subset; full-suite quality has2,271 questions. These are not full-suite response-time measurements, energy, provisioned GPU-hours or throughput. Paired question and five-host bootstrap intervals, exact-answer parity and acquisition accounting are in the detailed cost report.

[Detailed measured cost report](/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b328_compiled_source_policy/target_cost/REPORT.md).


Detailed reports: [full suite](/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b328_compiled_source_policy/benchmark/REPORT.md), [fresh source-held](/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b328_compiled_source_policy/fresh/REPORT.md).

**Cost uncertainty:** The initial20-question Gemma GPU-work interval includes zero. The completed fixed80 independent replication is reported below; it does not pool the initial20. Qwen3 wall-time uncertainty also remains wider than its GPU-work interval.

<!-- GEMMA COST REPLICATION START -->

### Gemma independent fixed80 cost replication

| Model | n | VisDoM mean CUDA s | SCOPE-C mean CUDA s | CUDA work saved | Wall time saved |
|---|---:|---:|---:|---:|---:|
| Gemma4-E4B | 80 | 122.13 | 97.64 | 20.06% | 20.08% |

This is a single fixed replication on all80 remaining original cost-panel questions. The initial20 are not pooled into its interval, and no question is selected or excluded using quality, policy actions or measured cost. QA prompts, weights and policy remain frozen. All80 actual compiled/fusion outputs reproduce the full-suite quality answers byte for byte.

GPU-work savings supported by both host and actual-source-component intervals: **True**. Exact intervals: {"mean_saved": 24.496266773605345, "paired_question95CI_seconds": [11.166475868511196, 38.33722050925254], "host_bootstrap": {"saving_percent": 20.05679263017216, "ci95_percent": [10.156966387822592, 30.315465450376365], "clusters": 19, "bootstrap_replicates": 5000}, "source_component_bootstrap": {"saving_percent": 20.05679263017216, "ci95_percent": [10.044666471111665, 30.94695318573715], "clusters": 51, "bootstrap_replicates": 5000}}.

These are average savings: 51/80 adaptive requests are slower. Observed p95 wall time is 123.65s versus 94.58s for fusion. The optional expensive branch increases tail latency.

[Independent replication report](/lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b328_compiled_source_policy/target_cost_replication/REPORT.md).

<!-- GEMMA COST REPLICATION END -->
