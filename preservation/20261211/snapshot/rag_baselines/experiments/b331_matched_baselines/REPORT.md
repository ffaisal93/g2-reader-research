# Current vLLM baseline and SCOPE-C comparison

Four new baselines use the B330 serving profiles, questions, fixed pages, pixel cap, chat transport, and anonymous grading rubric. Algorithms retain their own prompts, output caps, and retrieval queries. B330 SCOPE-C/VisDoM results are reused unchanged.

Times are measured complete warm requests, excluding model loading and explicit warmups. Different acquisition jobs supply the B330 and B331 rows: these are comparable profiles, not same-host paired timings. All pipeline steps are freshly executed within each baseline measurement.

| Model | Method | Cases | Strict | Factual | Complete | Avg3 | Mean s | Median s | p95 s | Generator + critic GPUs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| q3 | SCOPE-C (B330) | 2271 | 47.91 | 55.13 | 74.42 | 59.15 | 13.632 | 14.651 | 27.195 | 1 + 1 |
| q3 | VisDoM control (B330) | 2271 | 45.31 | 56.23 | 65.39 | 55.64 | 15.455 | 15.301 | 18.196 | 1 + 0 |
| q3 | visual_rag | 2271 | 35.89 | 49.23 | 58.04 | 47.72 | 3.647 | 3.533 | 5.853 | 1 + 0 |
| q3 | text_rag | 2271 | 32.45 | 41.35 | 54.21 | 42.67 | 2.863 | 2.721 | 4.892 | 1 + 0 |
| q3 | dr_v | 2271 | 43.81 | 50.46 | 72.52 | 55.60 | 10.401 | 10.717 | 14.724 | 1 + 0 |
| q3 | dr_vt | 2271 | 45.84 | 51.87 | 75.78 | 57.83 | 11.443 | 12.100 | 15.689 | 1 + 0 |
| q35 | SCOPE-C (B330) | 2271 | 52.09 | 59.23 | 77.41 | 62.91 | 17.211 | 15.506 | 37.578 | 1 + 1 |
| q35 | VisDoM control (B330) | 2271 | 46.15 | 53.15 | 65.79 | 55.03 | 38.339 | 38.166 | 47.886 | 1 + 0 |
| q35 | visual_rag | 2271 | 47.56 | 58.48 | 66.80 | 57.61 | 4.865 | 4.652 | 7.933 | 1 + 0 |
| q35 | text_rag | 2271 | 30.38 | 42.62 | 51.48 | 41.49 | 4.191 | 4.179 | 7.165 | 1 + 0 |
| q35 | dr_v | 2271 | 49.76 | 57.02 | 75.43 | 60.74 | 15.243 | 15.026 | 22.783 | 1 + 0 |
| q35 | dr_vt | 2271 | 50.07 | 56.63 | 75.21 | 60.63 | 17.964 | 17.389 | 27.935 | 1 + 0 |
| gemma4_e4b | SCOPE-C (B330) | 2271 | 54.21 | 69.04 | 69.93 | 64.39 | 33.726 | 42.106 | 64.234 | 1 + 1 |
| gemma4_e4b | VisDoM control (B330) | 2271 | 52.49 | 68.25 | 67.68 | 62.81 | 40.645 | 40.468 | 50.470 | 1 + 0 |
| gemma4_e4b | visual_rag | 2271 | 29.46 | 50.73 | 48.97 | 43.05 | 3.256 | 2.346 | 10.377 | 1 + 0 |
| gemma4_e4b | text_rag | 2271 | 34.74 | 61.96 | 47.25 | 47.98 | 3.328 | 2.496 | 9.298 | 1 + 0 |
| gemma4_e4b | dr_v | 2271 | 30.43 | 52.93 | 48.48 | 43.95 | 7.743 | 6.708 | 14.976 | 1 + 0 |
| gemma4_e4b | dr_vt | 2271 | 39.37 | 57.86 | 58.48 | 51.90 | 8.811 | 7.778 | 16.864 | 1 + 0 |

DR-VT retains its own SEARCH-based dataset-local BM25 retrieval, included in response time. Text RAG uses original-question chunks. Direct text/visual RAG caps are 256; DR solvers use 512; VisDoM readers/fusion use 512/1,000. These are complete-method comparisons, not equal-total-token-budget ablations.

All B331 methods have one active model GPU. The allocation layout reserves a second idle GPU per worker to match B330 CPU/server density; it is not required by standalone baseline inference. Response time is not GPU busy time, energy, or throughput. Historical vLLM scores remain in the original tables.
