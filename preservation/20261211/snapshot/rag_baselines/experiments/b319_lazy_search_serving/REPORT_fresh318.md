# Same adaptive policy, demand-driven SEARCH

The policy, weights, prompts and thresholds are unchanged. Because the textual reader uses only the original question and cached chunks, SEARCH can wait until the planning branch is requested. Every answer, route and source score is checked against the original prospective run after actual execution. All48 original confirmation members per checkpoint are included.

| Model | Strongest fixed Avg3 | Adaptive Avg3 | Latency saved vs always planning | CUDA time saved vs always planning | Latency saved vs original adaptive schedule | CUDA time saved vs original adaptive schedule |
|---|---:|---:|---:|---:|---:|---:|
| q3 | 47.92% | 54.17% | 11.66% | 25.26% | 2.24% | 6.00% |
| q35 | 50.69% | 50.69% | 34.91% | 42.73% | 16.85% | 25.49% |
| gemma4_e4b | 56.25% | 56.25% | 21.98% | 13.75% | 5.25% | 8.76% |

The cost comparison is paired and counterbalanced on four hosts/model. All cache snapshots, suffix queries and readouts are charged. Source-cluster and host bootstrap intervals are in RESULTS_fresh318.json. Cold startup, acquisition retries, energy and continuous-batching throughput are outside this warm-service measurement.

Quality labels are reused only after byte-equivalence verification; this is an execution-only confirmation on the same48 questions, not another independent quality sample. The best fixed control can be cheaper than the adaptive system: cost savings here are versus always planning and the earlier adaptive schedule, not universal domination of every static actor.

Avg3 equality does not mean every metric ties: Qwen3.5 strict correctness is17/48 versus19/48 for matched fusion, while its completeness is32/48 versus29/48. The small, source-clustered native/known-chart cohort does not prove population non-inferiority or full-benchmark performance.
