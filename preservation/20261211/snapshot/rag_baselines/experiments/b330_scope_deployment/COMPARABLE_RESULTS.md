# Full-benchmark vLLM comparison

2,271 identical questions per model. Historical baseline quality is reused; full SCOPE-C generation and anonymous grading are in progress. No pilot score is substituted for a full-benchmark score.

All input questions, visual page lists, and original-question text retrieval lists were checked against the historical multifamily input file and match exactly. Method-specific evidence requests and prompts differ by design. The new run uses vLLM generation and the unchanged native-HF SCOPE-C critic.

| Model | Method | Strict | Factual | Complete | Avg3 | Provenance |
|---|---|---:|---:|---:|---:|---|
| Qwen3-VL-2B | VisDoM | 43.99 | 54.82 | 66.05 | 54.95 | Historical vLLM |
| Qwen3-VL-2B | DR-V | 44.65 | 51.48 | 71.95 | 56.03 | Historical vLLM |
| Qwen3-VL-2B | DR-VT | 45.40 | 51.92 | 75.96 | 57.76 | Historical vLLM |
| Qwen3-VL-2B | SCOPE-C | 47.91 | 55.13 | 74.42 | 59.15 | New full run |
| Qwen3-VL-2B | VisDoM control (current formatting) | 45.31 | 56.23 | 65.39 | 55.64 | New full run |
| Qwen3.5-2B | VisDoM | 46.24 | 53.81 | 63.85 | 54.63 | Historical vLLM |
| Qwen3.5-2B | DR-V | 50.95 | 57.73 | 76.53 | 61.73 | Historical vLLM |
| Qwen3.5-2B | DR-VT | 49.05 | 56.54 | 75.52 | 60.37 | Historical vLLM |
| Qwen3.5-2B | SCOPE-C | 52.09 | 59.23 | 77.41 | 62.91 | New full run |
| Qwen3.5-2B | VisDoM control (current formatting) | 46.15 | 53.15 | 65.79 | 55.03 | New full run |
| Gemma-4-E4B | VisDoM | 50.37 | 66.05 | 63.98 | 60.14 | Historical vLLM |
| Gemma-4-E4B | DR-V | 31.18 | 51.78 | 50.02 | 44.33 | Historical vLLM |
| Gemma-4-E4B | DR-VT | 40.07 | 57.20 | 59.49 | 52.25 | Historical vLLM |
| Gemma-4-E4B | SCOPE-C | 54.21 | 69.04 | 69.93 | 64.39 | New full run |
| Gemma-4-E4B | VisDoM control (current formatting) | 52.49 | 68.25 | 67.68 | 62.81 | New full run |

Historical VisDoM and the new control share released reader/fusion budgets (512/512/1,000) and the generic answer instruction. Source serialization differs: the new control adds page/chunk identifiers and includes an explicit system message. They are reported as separate rows. Runtime/library versions also differ; using vLLM does not imply bit-identical generations.

SCOPE-C uses its frozen adaptive computation and trained source critic; DR-V and DR-VT retain their published fixed pipelines. This compares complete methods, not an isolated controller effect. Historical quality alone supplies no matched serving latency or GPU-cost measurement.

Historical score source: `papers/draft_refine_acl_20261030/data/results.csv`. New full records, grading and timing: `experiments/b330_scope_deployment/full/`. Original native-HF and pilot results remain unchanged.
