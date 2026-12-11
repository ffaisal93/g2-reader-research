# Actual adaptive-serving development pilot

The same frozen B313 method is used for every checkpoint: observe J/T, source-rank them, and execute planning only below a calibrated adequacy threshold. Source-verification weights are fitted on training data; old CHECK64 is repeatedly inspected development, not fresh confirmation.

| Model | n | Adaptive strict / factual / complete | Adaptive Avg3 | Best fixed Avg3 | Response time saved vs always planning | CUDA stage time saved vs always planning |
|---|---:|---|---:|---:|---:|---:|
| q3 | 64 | 32 / 37 / 51 | 62.50% | 62.50% | 19.94% | 31.19% |
| q35 | 64 | 32 / 38 / 49 | 61.98% | 59.90% | 26.01% | 22.72% |
| gemma4_e4b | 64 | 31 / 38 / 46 | 59.90% | 54.69% | 23.49% | 10.62% |

Counts are out of n, in strict/factual/complete order. Avg3 is their equal mean. Incomplete panels can be biased by completion time and are not final results. Exact confidence intervals, source-stratum outcomes and standalone-J costs are in the JSON.

All executed QA answers, routes and source scores pass parity checks. Cost includes actual cache snapshots, suffix queries and both readouts. Two resident replicas, warmed and counterbalanced; no graph replay, model loading, energy or throughput claim. Summed CUDA intervals are not provisioned GPU-hours.

J sees images plus scoped supporting chunks. Native pages use top-five retrieval from the target paper plus nine hashed distractor papers; BM25 is scoped to visually retrieved document IDs. Chart questions use one known original human-TRAIN chart. The fusion quality control uses those same inputs, not historical global textual retrieval. This is neither the full VisDoM benchmark nor a fresh quality confirmation.
