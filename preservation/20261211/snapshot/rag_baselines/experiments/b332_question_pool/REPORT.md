# Complete comparison with question-specific document pools

Visual RAG and DR-V are retained from B331: neither uses BM25 text, and their visual inputs passed the document-pool audit. The other four methods use the completed B332 corrected-pool reruns. Every row covers all 2,271 questions for its reader model. SCOPE-C is stored internally as `compiled`.

| Model | Method | Cases | Strict | Factual | Complete | Avg3 | Mean s | Result source |
|---|---|---:|---:|---:|---:|---:|---:|---|
| q3 | Visual RAG | 2271 | 35.89 | 49.23 | 58.04 | 47.72 | 3.647 | B331, unchanged visual inputs |
| q3 | Text RAG | 2271 | 35.36 | 44.21 | 60.28 | 46.62 | 2.916 | B332, corrected text pool |
| q3 | VisDoM control | 2271 | 44.65 | 55.17 | 65.92 | 55.25 | 15.442 | B332, corrected text pool |
| q3 | DR-V | 2271 | 43.81 | 50.46 | 72.52 | 55.60 | 10.401 | B331, unchanged visual inputs |
| q3 | DR-VT | 2271 | 46.32 | 52.40 | 76.93 | 58.55 | 11.518 | B332, corrected text pool |
| q3 | SCOPE-C | 2271 | 47.69 | 55.57 | 76.18 | 59.81 | 13.551 | B332, corrected text pool |
| q35 | Visual RAG | 2271 | 47.56 | 58.48 | 66.80 | 57.61 | 4.865 | B331, unchanged visual inputs |
| q35 | Text RAG | 2271 | 32.14 | 43.99 | 53.50 | 43.21 | 4.183 | B332, corrected text pool |
| q35 | VisDoM control | 2271 | 47.73 | 55.26 | 66.23 | 56.41 | 38.004 | B332, corrected text pool |
| q35 | DR-V | 2271 | 49.76 | 57.02 | 75.43 | 60.74 | 15.243 | B331, unchanged visual inputs |
| q35 | DR-VT | 2271 | 49.80 | 56.63 | 75.43 | 60.62 | 18.443 | B332, corrected text pool |
| q35 | SCOPE-C | 2271 | 50.68 | 57.11 | 77.28 | 61.69 | 17.256 | B332, corrected text pool |
| gemma4_e4b | Visual RAG | 2271 | 29.46 | 50.73 | 48.97 | 43.05 | 3.256 | B331, unchanged visual inputs |
| gemma4_e4b | Text RAG | 2271 | 37.52 | 63.32 | 51.17 | 50.67 | 3.368 | B332, corrected text pool |
| gemma4_e4b | VisDoM control | 2271 | 52.31 | 67.86 | 67.94 | 62.70 | 41.006 | B332, corrected text pool |
| gemma4_e4b | DR-V | 2271 | 30.43 | 52.93 | 48.48 | 43.95 | 7.743 | B331, unchanged visual inputs |
| gemma4_e4b | DR-VT | 2271 | 40.03 | 58.61 | 59.49 | 52.71 | 8.818 | B332, corrected text pool |
| gemma4_e4b | SCOPE-C | 2271 | 54.21 | 69.48 | 69.79 | 64.49 | 33.155 | B332, corrected text pool |

Times exclude model loading, warmup and initial precomputed retrieval. DR-VT includes its generated SEARCH-query retrieval. Measurements come from separate jobs; these are not paired same-host timings.

<!-- COMPLETE_COMPARISON_END -->

# Question-specific BM25 document-pool correction

Only the text retrieval pool and its BM25 corpus statistics change. Same questions, extracted chunks, tokenizer, top-five retrieval, reader checkpoints, prompts, output caps, visual pages, and anonymous judge. No retraining or policy tuning. Old files remain unchanged.

Retrieval audit: 2271 questions; 2102 original-question top-five selections changed; 1528 previously had chunks outside their allowed pool. All corrected chunks and existing visual pages pass document-membership checks.

Timings exclude model loading and warmup. Text RAG, VisDoM and SCOPE-C use precomputed original-question chunks, so their times exclude initial retrieval. DR-VT includes SEARCH-based retrieval but excludes offline index construction. These are not complete corpus-to-answer latency figures. Historical/current jobs are separate allocations.

| Model | Method | Cases | Old Avg3 | New Strict | New Factual | New Complete | New Avg3 | Δ Avg3 pp | Old mean s | New mean s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q3 | Text RAG | 2271 | 42.67 | 35.36 | 44.21 | 60.28 | 46.62 | 3.95 | 2.863 | 2.916 |
| q3 | VisDoM control | 2271 | 55.64 | 44.65 | 55.17 | 65.92 | 55.25 | -0.40 | 15.455 | 15.442 |
| q3 | DR-VT | 2271 | 57.83 | 46.32 | 52.40 | 76.93 | 58.55 | 0.72 | 11.443 | 11.518 |
| q3 | SCOPE-C | 2271 | 59.15 | 47.69 | 55.57 | 76.18 | 59.81 | 0.66 | 13.632 | 13.551 |
| q35 | Text RAG | 2271 | 41.49 | 32.14 | 43.99 | 53.50 | 43.21 | 1.72 | 4.191 | 4.183 |
| q35 | VisDoM control | 2271 | 55.03 | 47.73 | 55.26 | 66.23 | 56.41 | 1.38 | 38.339 | 38.004 |
| q35 | DR-VT | 2271 | 60.63 | 49.80 | 56.63 | 75.43 | 60.62 | -0.01 | 17.964 | 18.443 |
| q35 | SCOPE-C | 2271 | 62.91 | 50.68 | 57.11 | 77.28 | 61.69 | -1.22 | 17.211 | 17.256 |
| gemma4_e4b | Text RAG | 2271 | 47.98 | 37.52 | 63.32 | 51.17 | 50.67 | 2.69 | 3.328 | 3.368 |
| gemma4_e4b | VisDoM control | 2271 | 62.81 | 52.31 | 67.86 | 67.94 | 62.70 | -0.10 | 40.645 | 41.006 |
| gemma4_e4b | DR-VT | 2271 | 51.90 | 40.03 | 58.61 | 59.49 | 52.71 | 0.81 | 8.811 | 8.818 |
| gemma4_e4b | SCOPE-C | 2271 | 64.39 | 54.21 | 69.48 | 69.79 | 64.49 | 0.10 | 33.726 | 33.155 |
