# Full BGE-1.5@7 comparison

Visual RAG and DR-V retain B331 visual-only results; text-dependent methods use BGE@7. Changes from B332 are both the retriever and the number of text chunks. All rows cover 2,271 questions.

| Model | Method | Strict | Factual | Complete | Avg3 | Mean s |
|---|---|---:|---:|---:|---:|---:|
| q3 | Visual RAG | 35.89 | 49.23 | 58.04 | 47.72 | 3.647 |
| q3 | Text RAG | 35.89 | 45.05 | 60.59 | 47.17 | 2.957 |
| q3 | VisDoM control | 45.18 | 56.63 | 65.74 | 55.85 | 15.485 |
| q3 | DR-V | 43.81 | 50.46 | 72.52 | 55.60 | 10.401 |
| q3 | DR-VT | 44.78 | 51.34 | 75.61 | 57.24 | 11.734 |
| q3 | SCOPE-C | 47.86 | 55.35 | 76.40 | 59.87 | 13.434 |
| q35 | Visual RAG | 47.56 | 58.48 | 66.80 | 57.61 | 4.865 |
| q35 | Text RAG | 31.70 | 44.65 | 52.80 | 43.05 | 4.506 |
| q35 | VisDoM control | 48.66 | 55.61 | 66.93 | 57.07 | 38.693 |
| q35 | DR-V | 49.76 | 57.02 | 75.43 | 60.74 | 15.243 |
| q35 | DR-VT | 50.42 | 56.89 | 75.83 | 61.05 | 18.824 |
| q35 | SCOPE-C | 52.00 | 58.26 | 78.29 | 62.85 | 17.952 |
| gemma4_e4b | Visual RAG | 29.46 | 50.73 | 48.97 | 43.05 | 3.256 |
| gemma4_e4b | Text RAG | 38.75 | 63.41 | 52.40 | 51.52 | 3.749 |
| gemma4_e4b | VisDoM control | 52.53 | 66.75 | 69.22 | 62.84 | 41.440 |
| gemma4_e4b | DR-V | 30.43 | 52.93 | 48.48 | 43.95 | 7.743 |
| gemma4_e4b | DR-VT | 40.69 | 57.77 | 60.68 | 53.05 | 9.166 |
| gemma4_e4b | SCOPE-C | 54.60 | 68.08 | 71.20 | 64.63 | 33.151 |


# BGE-1.5 top7 versus question-scoped BM25 top5

BGE-base-en-v1.5 top7 versus B332 question-scoped BM25 top5. Same source chunks, allowed documents, reader weights, policies, prompts, output caps, visual pages and judge. Both retriever and chunk count change. No training or retuning.

Retrieval audit: 2271 questions; 2270 original-question top-five selections changed; 0 previously had chunks outside their allowed pool. All corrected chunks and existing visual pages pass document-membership checks.

Timings exclude model loading and warmup. Text RAG, VisDoM and SCOPE-C use precomputed original-question chunks, so their times exclude initial retrieval. DR-VT includes SEARCH-based retrieval but excludes offline index construction. These are not complete corpus-to-answer latency figures. Historical/current jobs are separate allocations.

| Model | Method | Cases | Old Avg3 | New Strict | New Factual | New Complete | New Avg3 | Δ Avg3 pp | Old mean s | New mean s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q3 | Text RAG | 2271 | 46.62 | 35.89 | 45.05 | 60.59 | 47.17 | 0.56 | 2.916 | 2.957 |
| q3 | VisDoM control | 2271 | 55.25 | 45.18 | 56.63 | 65.74 | 55.85 | 0.60 | 15.442 | 15.485 |
| q3 | DR-VT | 2271 | 58.55 | 44.78 | 51.34 | 75.61 | 57.24 | -1.31 | 11.518 | 11.734 |
| q3 | SCOPE-C | 2271 | 59.81 | 47.86 | 55.35 | 76.40 | 59.87 | 0.06 | 13.551 | 13.434 |
| q35 | Text RAG | 2271 | 43.21 | 31.70 | 44.65 | 52.80 | 43.05 | -0.16 | 4.183 | 4.506 |
| q35 | VisDoM control | 2271 | 56.41 | 48.66 | 55.61 | 66.93 | 57.07 | 0.66 | 38.004 | 38.693 |
| q35 | DR-VT | 2271 | 60.62 | 50.42 | 56.89 | 75.83 | 61.05 | 0.43 | 18.443 | 18.824 |
| q35 | SCOPE-C | 2271 | 61.69 | 52.00 | 58.26 | 78.29 | 62.85 | 1.16 | 17.256 | 17.952 |
| gemma4_e4b | Text RAG | 2271 | 50.67 | 38.75 | 63.41 | 52.40 | 51.52 | 0.85 | 3.368 | 3.749 |
| gemma4_e4b | VisDoM control | 2271 | 62.70 | 52.53 | 66.75 | 69.22 | 62.84 | 0.13 | 41.006 | 41.440 |
| gemma4_e4b | DR-VT | 2271 | 52.71 | 40.69 | 57.77 | 60.68 | 53.05 | 0.34 | 8.818 | 9.166 |
| gemma4_e4b | SCOPE-C | 2271 | 64.49 | 54.60 | 68.08 | 71.20 | 64.63 | 0.13 | 33.155 | 33.151 |
