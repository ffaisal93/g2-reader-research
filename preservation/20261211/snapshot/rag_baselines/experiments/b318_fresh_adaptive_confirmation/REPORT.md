# Frozen independent-source adaptive confirmation

Policy and weights were frozen before selecting this panel. No confirmation label enters fitting, thresholds, or policy selection. This small native/known-chart cohort is separate from the full VisDoM benchmark.

| Model | Strongest fixed control | Fixed Avg3 | Adaptive Avg3 | Strict / factual / complete | Latency saved vs always planning | CUDA time saved vs always planning |
|---|---|---:|---:|---|---:|---:|
| q3 | joint | 47.92% | 54.17% | 20 / 26 / 32 | 5.91% | 20.84% |
| q35 | fusion | 50.69% | 50.69% | 17 / 24 / 32 | 23.49% | 24.96% |
| gemma4_e4b | joint | 56.25% | 56.25% | 21 / 32 / 28 | 18.14% | 6.07% |

Counts out of48. Avg3 is the equal mean of strict correctness, factuality and completeness. Best fixed is an offline reported control, never an online oracle. Joint/text/refined/fusion controls all receive identical supplied sources. Quality is judged offline by the unchanged anonymous27B primary rubric, not certified human truth.

Actual cost compares counterbalanced, fully executed adaptive and always-planning reference requests on two warm resident replicas. It includes all verification/cache work. Model loading, acquisition retries, energy, provisioned GPU-hours and throughput are separate from this service-latency measurement. Interrupted paired acquisitions are retained in records.

Stratum outcomes, confidence intervals, routes and every fixed actor are in RESULTS.json. An observed small-panel win does not prove population non-inferiority or success on every model family. No thresholds may be retuned on these outcomes.
