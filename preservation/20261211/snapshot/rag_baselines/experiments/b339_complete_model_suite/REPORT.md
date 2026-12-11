# Five-model, seven-method evaluation

Phase: **complete**

One measured run per question on the same 2,271 benchmark questions, BGE@7 text and five retrieved page images.
Completed earlier measurements are retained with their original experiment provenance. New model sizes receive their own verification adapter, readouts and calibrated route policy.

| Model | Method | Answers | Strict | Factual | Complete | Avg3 | Mean online s | Source |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-VL-2B-Instruct | Visual RAG | 2271 | 35.89 | 49.23 | 58.04 | 47.72 | 3.647 | b331_matched_baselines |
| Qwen3-VL-2B-Instruct | Textual RAG | 2271 | 35.89 | 45.05 | 60.59 | 47.17 | 2.957 | b334_bge7 |
| Qwen3-VL-2B-Instruct | Modality fusion | 2271 | 45.18 | 56.63 | 65.74 | 55.85 | 15.485 | b334_bge7 |
| Qwen3-VL-2B-Instruct | DR-V | 2271 | 43.81 | 50.46 | 72.52 | 55.60 | 10.401 | b331_matched_baselines |
| Qwen3-VL-2B-Instruct | DR-VT | 2271 | 44.78 | 51.34 | 75.61 | 57.24 | 11.734 | b334_bge7 |
| Qwen3-VL-2B-Instruct | Check-and-Refine | 2271 | 47.73 | 55.22 | 76.62 | 59.86 | 15.202 | b339_complete_model_suite |
| Qwen3-VL-2B-Instruct | Adaptive-Refine | 2271 | 47.86 | 55.35 | 76.40 | 59.87 | 13.434 | b334_bge7 |
| Qwen3.5-2B | Visual RAG | 2271 | 47.56 | 58.48 | 66.80 | 57.61 | 4.865 | b331_matched_baselines |
| Qwen3.5-2B | Textual RAG | 2271 | 31.70 | 44.65 | 52.80 | 43.05 | 4.506 | b334_bge7 |
| Qwen3.5-2B | Modality fusion | 2271 | 48.66 | 55.61 | 66.93 | 57.07 | 38.693 | b334_bge7 |
| Qwen3.5-2B | DR-V | 2271 | 49.76 | 57.02 | 75.43 | 60.74 | 15.243 | b331_matched_baselines |
| Qwen3.5-2B | DR-VT | 2271 | 50.42 | 56.89 | 75.83 | 61.05 | 18.824 | b334_bge7 |
| Qwen3.5-2B | Check-and-Refine | 2271 | 51.65 | 58.04 | 78.51 | 62.73 | 19.461 | b339_complete_model_suite |
| Qwen3.5-2B | Adaptive-Refine | 2271 | 52.00 | 58.26 | 78.29 | 62.85 | 17.952 | b334_bge7 |
| Qwen3.5-4B | Visual RAG | 2271 | 52.62 | 70.41 | 65.65 | 62.89 | 6.747 | b336_qwen35_4b_baselines |
| Qwen3.5-4B | Textual RAG | 2271 | 43.86 | 57.16 | 63.36 | 54.79 | 4.930 | b336_qwen35_4b_baselines |
| Qwen3.5-4B | Modality fusion | 2271 | 64.07 | 71.07 | 79.61 | 71.58 | 52.270 | b336_qwen35_4b_baselines |
| Qwen3.5-4B | DR-V | 2271 | 58.39 | 68.43 | 75.47 | 67.43 | 21.564 | b336_qwen35_4b_baselines |
| Qwen3.5-4B | DR-VT | 2271 | 62.35 | 69.53 | 81.42 | 71.10 | 27.957 | b336_qwen35_4b_baselines |
| Qwen3.5-4B | Check-and-Refine | 2271 | 63.41 | 70.28 | 82.96 | 72.21 | 15.855 | b339_complete_model_suite |
| Qwen3.5-4B | Adaptive-Refine | 2271 | 63.41 | 70.28 | 82.96 | 72.21 | 16.157 | b339_complete_model_suite |
| Gemma-4-E4B-it | Visual RAG | 2271 | 29.46 | 50.73 | 48.97 | 43.05 | 3.256 | b331_matched_baselines |
| Gemma-4-E4B-it | Textual RAG | 2271 | 38.75 | 63.41 | 52.40 | 51.52 | 3.749 | b334_bge7 |
| Gemma-4-E4B-it | Modality fusion | 2271 | 52.53 | 66.75 | 69.22 | 62.84 | 41.440 | b334_bge7 |
| Gemma-4-E4B-it | DR-V | 2271 | 30.43 | 52.93 | 48.48 | 43.95 | 7.743 | b331_matched_baselines |
| Gemma-4-E4B-it | DR-VT | 2271 | 40.69 | 57.77 | 60.68 | 53.05 | 9.166 | b334_bge7 |
| Gemma-4-E4B-it | Check-and-Refine | 2271 | 50.20 | 67.55 | 65.79 | 61.18 | 8.200 | b339_complete_model_suite |
| Gemma-4-E4B-it | Adaptive-Refine | 2271 | 54.60 | 68.08 | 71.20 | 64.63 | 33.151 | b334_bge7 |
| Qwen3-VL-32B-Instruct | Visual RAG | 2271 | 55.44 | 73.01 | 67.33 | 65.26 | 11.634 | b339_complete_model_suite |
| Qwen3-VL-32B-Instruct | Textual RAG | 2271 | 52.66 | 62.22 | 72.17 | 62.35 | 9.211 | b339_complete_model_suite |
| Qwen3-VL-32B-Instruct | Modality fusion | 2271 | 67.64 | 74.28 | 80.67 | 74.20 | 54.932 | b339_complete_model_suite |
| Qwen3-VL-32B-Instruct | DR-V | 2271 | 66.97 | 72.26 | 86.44 | 75.22 | 25.178 | b339_complete_model_suite |
| Qwen3-VL-32B-Instruct | DR-VT | 2271 | 69.79 | 73.89 | 90.09 | 77.92 | 30.238 | b339_complete_model_suite |
| Qwen3-VL-32B-Instruct | Check-and-Refine | 2271 | 69.09 | 74.50 | 87.14 | 76.91 | 22.595 | b339_complete_model_suite |
| Qwen3-VL-32B-Instruct | Adaptive-Refine | 2271 | 69.00 | 74.28 | 87.05 | 76.78 | 22.479 | b339_complete_model_suite |

Fully scored cells: 35/35.

New work starts only after the shared-corpus Content Graph experiments (32B plus three model-specific small-model runs) passes its final audit. The earlier author-code run is paused at the user’s request. Content Graph construction belongs to that earlier experiment and is not required for these seven methods.
Online timings exclude loading, training, offline indexing and judge calls. Initial BGE retrieval is precomputed, as in B334; DR-VT retains its Search-query retrieval in measured execution. The 32B generator and native checker each span two GPUs. Generation-service duration is not CUDA busy time.
Timing protocol difference: the23 historical cells used a separate method warm-up pass. The12 new cells did not, so their recorded means include first-request effects. Avoid attributing small cross-run time differences to the method. A separate matched64-question warm timing panel is recorded in `../b346_matched_warm_timing/REPORT.md`; it is not the full-benchmark timing mean.
Invalid source-teacher annotations are withheld from checker fitting. Policies are selected on public development data, with no benchmark reference or judge outcomes available online. A failed route-policy promotion retains Check-and-Refine and is reported explicitly.
For Qwen3-VL-2B-Instruct, Qwen3.5-4B, Qwen3-VL-32B-Instruct, the frozen outer policy always chooses Check-and-Refine. These two method labels therefore use the same answering rule. Their independently measured runs can differ in wording, judged scores and wall time; those differences are not evidence of a route-policy benefit.
