# Adaptive solver and cheap-draft escalation: fresh training-source pilot

Development:128previously observed questions. Confirmation:96new source documents with no relevant-image hash overlap. Frozen outcome regressors are fitted only on development. Neither benchmark outcomes nor confirmation labels are used for fitting, alternative selection or thresholds. Corpus: a shared pilot-local OCR/BM25 index, not the full benchmark corpus. These are exploratory source-held-out pilot results, not full-benchmark scores.

All final answer caps512; direct draft256. No27B model is deployed. Learned heads use sparse features or frozen110M BGE features plus ridge regression. Cached answers and their unchanged frozen-judge assessments are replayed to evaluate routing. Logical generative-call savings exclude feature-encoder compute and do not establish latency savings.

| Model | Method | Strict | Factual | Complete | Average | Generative calls/question |
|---|---|---:|---:|---:|---:|---:|
| q3 | direct | 33.33% | 45.83% | 60.42% | 46.53% | 1.00 |
| q3 | preserve | 50.00% | 52.08% | 91.67% | 64.58% | 6.00 |
| q3 | evidence_first | 46.88% | 48.96% | 89.58% | 61.81% | 6.00 |
| q3 | conservative | 46.88% | 51.04% | 83.33% | 60.42% | 6.00 |
| q3 | unanchored | 46.88% | 48.96% | 92.71% | 62.85% | 6.00 |
| q3 | adaptive | 45.83% | 47.92% | 89.58% | 61.11% | 6.00 |
| q3 | learned_policy | 46.88% | 48.96% | 88.54% | 61.46% | 6.00 |
| q3 | learned_candidate | 47.92% | 50.00% | 89.58% | 62.50% | 7.00 |
| q3 | early_exit | 41.67% | 44.79% | 86.46% | 57.64% | 4.23 |
| q35 | direct | 52.08% | 68.75% | 67.71% | 62.85% | 1.00 |
| q35 | preserve | 54.17% | 60.42% | 84.38% | 66.32% | 6.00 |
| q35 | evidence_first | 54.17% | 62.50% | 83.33% | 66.67% | 6.00 |
| q35 | conservative | 53.12% | 62.50% | 82.29% | 65.97% | 6.00 |
| q35 | unanchored | 54.17% | 60.42% | 85.42% | 66.67% | 6.00 |
| q35 | adaptive | 48.96% | 56.25% | 82.29% | 62.50% | 6.00 |
| q35 | learned_policy | 55.21% | 60.42% | 85.42% | 67.01% | 6.00 |
| q35 | learned_candidate | 54.17% | 60.42% | 86.46% | 67.01% | 7.00 |
| q35 | early_exit | 52.08% | 59.38% | 82.29% | 64.58% | 3.03 |
| gemma4_e4b | direct | 41.67% | 50.00% | 79.17% | 56.94% | 1.00 |
| gemma4_e4b | preserve | 44.79% | 55.21% | 82.29% | 60.76% | 6.00 |
| gemma4_e4b | evidence_first | 43.75% | 56.25% | 79.17% | 59.72% | 6.00 |
| gemma4_e4b | conservative | 39.58% | 51.04% | 82.29% | 57.64% | 6.00 |
| gemma4_e4b | unanchored | 43.75% | 54.17% | 81.25% | 59.72% | 6.00 |
| gemma4_e4b | adaptive | 41.67% | 54.17% | 79.17% | 58.33% | 6.00 |
| gemma4_e4b | learned_policy | 41.67% | 54.17% | 78.12% | 57.99% | 6.00 |
| gemma4_e4b | learned_candidate | 45.83% | 58.33% | 80.21% | 61.46% | 7.00 |
| gemma4_e4b | early_exit | 44.79% | 57.29% | 81.25% | 61.11% | 5.22 |

## q3

Best fixed solver chosen on development: `evidence_first`.

Learned policy versus that fixed solver: {"mean_delta_pp": -0.34722222222222227, "mean_interval95_pp": [-3.1250000000000004, 2.430555555555556], "strict_delta_pp": 0.0, "strict_repairs": 2, "strict_harms": 2}.

Learned two-answer selector versus that fixed solver: {"mean_delta_pp": 0.6944444444444445, "mean_interval95_pp": [0.0, 2.0833333333333335], "strict_delta_pp": 1.0416666666666665, "strict_repairs": 1, "strict_harms": 0}.

Early gate versus always-adaptive: {"mean_delta_pp": -3.472222222222223, "mean_interval95_pp": [-7.638888888888889, 0.3472222222222225], "strict_delta_pp": -4.166666666666666, "strict_repairs": 2, "strict_harms": 6}.
Skips 35.42% of planning routes; estimated generative-call reduction 29.51%. Encoder overhead is additional. No measured latency claim.

Oracle composite ceilings (not deployable): policy 69.10%, direct/adaptive 63.89%.

## q35

Best fixed solver chosen on development: `unanchored`.

Learned policy versus that fixed solver: {"mean_delta_pp": 0.3472222222222223, "mean_interval95_pp": [-2.0833333333333335, 3.125], "strict_delta_pp": 1.0416666666666665, "strict_repairs": 2, "strict_harms": 1}.

Learned two-answer selector versus that fixed solver: {"mean_delta_pp": 0.3472222222222222, "mean_interval95_pp": [0.0, 1.0416666666666665], "strict_delta_pp": 0.0, "strict_repairs": 0, "strict_harms": 0}.

Early gate versus always-adaptive: {"mean_delta_pp": 2.083333333333333, "mean_interval95_pp": [-2.7777777777777772, 6.9444444444444455], "strict_delta_pp": 3.125, "strict_repairs": 6, "strict_harms": 3}.
Skips 59.38% of planning routes; estimated generative-call reduction 49.48%. Encoder overhead is additional. No measured latency claim.

Oracle composite ceilings (not deployable): policy 71.88%, direct/adaptive 69.10%.

## gemma4_e4b

Best fixed solver chosen on development: `evidence_first`.

Learned policy versus that fixed solver: {"mean_delta_pp": -1.7361111111111112, "mean_interval95_pp": [-6.597222222222221, 2.430555555555556], "strict_delta_pp": -2.083333333333333, "strict_repairs": 3, "strict_harms": 5}.

Learned two-answer selector versus that fixed solver: {"mean_delta_pp": 1.7361111111111112, "mean_interval95_pp": [-1.388888888888889, 5.208333333333333], "strict_delta_pp": 2.083333333333333, "strict_repairs": 3, "strict_harms": 1}.

Early gate versus always-adaptive: {"mean_delta_pp": 2.777777777777778, "mean_interval95_pp": [1.4802973661668753e-16, 5.902777777777779], "strict_delta_pp": 3.125, "strict_repairs": 3, "strict_harms": 0}.
Skips 15.62% of planning routes; estimated generative-call reduction 13.02%. Encoder overhead is additional. No measured latency claim.

Oracle composite ceilings (not deployable): policy 68.75%, direct/adaptive 69.79%.
