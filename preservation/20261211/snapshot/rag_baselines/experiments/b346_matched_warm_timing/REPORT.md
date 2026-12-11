# Matched warm timing panel

Phase: **complete**

All seven methods use the same64 previously fixed questions per model, with every method explicitly warmed before measurement. This separate panel does not replace the 2,271-question quality scores or claim a full-benchmark timing mean.

| Model | Method | Questions | Mean seconds | Median | P95 |
|---|---|---:|---:|---:|---:|
| Qwen3-VL-2B-Instruct | Visual RAG | 64 | 3.176 | 2.820 | 5.534 |
| Qwen3-VL-2B-Instruct | Textual RAG | 64 | 2.678 | 2.768 | 4.919 |
| Qwen3-VL-2B-Instruct | Modality fusion | 64 | 15.107 | 15.292 | 17.481 |
| Qwen3-VL-2B-Instruct | DR-V | 64 | 10.369 | 10.854 | 14.526 |
| Qwen3-VL-2B-Instruct | DR-VT | 64 | 11.489 | 12.459 | 15.050 |
| Qwen3-VL-2B-Instruct | Check-and-Refine | 64 | 12.191 | 12.768 | 25.150 |
| Qwen3-VL-2B-Instruct | Adaptive-Refine | 64 | 11.735 | 11.413 | 23.259 |
| Qwen3.5-2B | Visual RAG | 64 | 4.650 | 4.330 | 7.794 |
| Qwen3.5-2B | Textual RAG | 64 | 4.474 | 4.717 | 7.366 |
| Qwen3.5-2B | Modality fusion | 64 | 38.463 | 38.436 | 45.887 |
| Qwen3.5-2B | DR-V | 64 | 15.753 | 16.116 | 23.646 |
| Qwen3.5-2B | DR-VT | 64 | 19.176 | 17.933 | 32.301 |
| Qwen3.5-2B | Check-and-Refine | 64 | 17.016 | 15.871 | 34.576 |
| Qwen3.5-2B | Adaptive-Refine | 64 | 16.985 | 16.027 | 33.673 |
| Qwen3.5-4B | Visual RAG | 64 | 6.159 | 5.480 | 10.517 |
| Qwen3.5-4B | Textual RAG | 64 | 4.295 | 2.801 | 9.958 |
| Qwen3.5-4B | Modality fusion | 64 | 50.381 | 49.796 | 57.378 |
| Qwen3.5-4B | DR-V | 64 | 19.261 | 19.421 | 27.831 |
| Qwen3.5-4B | DR-VT | 64 | 25.433 | 24.519 | 36.468 |
| Qwen3.5-4B | Check-and-Refine | 64 | 15.845 | 17.089 | 27.481 |
| Qwen3.5-4B | Adaptive-Refine | 64 | 15.221 | 15.790 | 27.628 |
| Gemma-4-E4B-it | Visual RAG | 64 | 3.113 | 2.339 | 9.144 |
| Gemma-4-E4B-it | Textual RAG | 64 | 3.615 | 2.996 | 8.313 |
| Gemma-4-E4B-it | Modality fusion | 64 | 41.170 | 41.077 | 51.472 |
| Gemma-4-E4B-it | DR-V | 64 | 8.183 | 6.453 | 19.749 |
| Gemma-4-E4B-it | DR-VT | 64 | 9.466 | 7.615 | 20.184 |
| Gemma-4-E4B-it | Check-and-Refine | 64 | 7.048 | 5.527 | 14.603 |
| Gemma-4-E4B-it | Adaptive-Refine | 64 | 32.813 | 41.754 | 63.079 |
| Qwen3-VL-32B-Instruct | Visual RAG | 64 | 10.327 | 10.310 | 15.655 |
| Qwen3-VL-32B-Instruct | Textual RAG | 64 | 8.918 | 8.877 | 15.397 |
| Qwen3-VL-32B-Instruct | Modality fusion | 64 | 52.357 | 52.443 | 59.103 |
| Qwen3-VL-32B-Instruct | DR-V | 64 | 23.533 | 22.691 | 35.568 |
| Qwen3-VL-32B-Instruct | DR-VT | 64 | 27.941 | 26.946 | 42.662 |
| Qwen3-VL-32B-Instruct | Check-and-Refine | 64 | 22.625 | 23.644 | 35.995 |
| Qwen3-VL-32B-Instruct | Adaptive-Refine | 64 | 22.116 | 21.905 | 33.537 |

Initial BGE retrieval is precomputed; DR-VT Search-query retrieval and all source-checker work remain included. Fixed baselines leave their allocated checker devices idle. Per-question wall times include normal variation; small gaps are not evidence that identical answering rules have different algorithmic cost.
