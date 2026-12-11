# Frozen SCOPE-C: split vLLM-generation / HF-critic pilot

The learned policy, critic weights, prompts, image cap and output caps are unchanged. This is a backend-port experiment, not retraining.

First four predetermined questions per model, all FeTaQA; too small and narrow to establish a population quality or speed claim. Qwen3.5 early visual-only branch is not covered.
HTTP response durations are not CUDA busy time. Allocated two-GPU seconds = twice end-to-end wall time. Cold loading and explicit warmup excluded.

| Model | Cases | Exact SCOPE-C answers | Same outer action | Same refinement decision | Native SCOPE-C s | Split SCOPE-C s | Native fusion s | vLLM fusion s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q3 | 4 | 4 | 4 | 4 | 16.530 | 8.184 | 27.858 | 14.957 |
| q35 | 4 | 2 | 4 | 4 | 13.777 | 10.761 | 47.773 | 35.958 |
| gemma4_e4b | 4 | 2 | 4 | 4 | 47.802 | 32.788 | 63.092 | 42.932 |

## Decode work and separate critic overhead

The same prompts/caps do not guarantee identical intermediate generations across backends. These are end-to-end deployment timings, not pure same-token kernel speedups.

| Model | Native SCOPE-C tokens | Split SCOPE-C tokens | Native fusion tokens | vLLM fusion tokens | HF source prefill s | Critic checks s |
|---|---:|---:|---:|---:|---:|---:|
| q3 | 496.75 | 381.75 | 1054.25 | 1062.75 | 1.581 | 0.306 |
| q35 | 353.25 | 346.25 | 1565.50 | 1326.50 | 1.814 | 0.262 |
| gemma4_e4b | 875.00 | 1052.50 | 1165.00 | 1470.75 | 1.745 | 0.242 |

The one discarded HF prefill token per SCOPE execution is additionally charged in latency. Source-prefill time overlaps generation; these component durations must not be added to the end-to-end column.

## Input-format audit

Role text and external image bytes/caps are fixed, but backend rendering must also be audited. The constant-input role token-length deltas below are split minus native; equal lengths do not prove token-ID equality.
- q3: observed initial-role token-count deltas [0].
- q35: observed initial-role token-count deltas [0].
- gemma4_e4b: observed initial-role token-count deltas [1].

Gemma has one extra reported input token in its vLLM rendering. Its smoke-test quality/cost results are preliminary; exact prompt-token alignment should be resolved before claiming an identical-token backend comparison.

## Offline anonymous quality check

| Model | Backend | Method | Strict | Factual | Complete | Avg3 |
|---|---|---|---:|---:|---:|---:|
| q3 | native | compiled | 75.00 | 75.00 | 100.00 | 83.33 |
| q3 | native | fusion | 75.00 | 75.00 | 75.00 | 75.00 |
| q3 | split | compiled | 75.00 | 75.00 | 100.00 | 83.33 |
| q3 | split | fusion | 50.00 | 50.00 | 100.00 | 66.67 |
| q35 | native | compiled | 75.00 | 75.00 | 100.00 | 83.33 |
| q35 | native | fusion | 50.00 | 50.00 | 50.00 | 50.00 |
| q35 | split | compiled | 75.00 | 75.00 | 100.00 | 83.33 |
| q35 | split | fusion | 75.00 | 75.00 | 100.00 | 83.33 |
| gemma4_e4b | native | compiled | 50.00 | 50.00 | 75.00 | 58.33 |
| gemma4_e4b | native | fusion | 50.00 | 50.00 | 75.00 | 58.33 |
| gemma4_e4b | split | compiled | 75.00 | 75.00 | 75.00 | 75.00 |
| gemma4_e4b | split | fusion | 75.00 | 75.00 | 75.00 | 75.00 |

## Generated-text repeatability

Warmup/measurement string differences are disclosed diagnostics, not silently counted as errors or discarded. All differing warm answers are also graded anonymously.

Differing warm answers graded: 1. See RESULTS.json for all per-candidate flags.

All measured and differing warm answers have valid anonymous quality labels. These small-panel results do not establish full-benchmark quality retention or serving throughput. No aggregate historical result table has been overwritten.
