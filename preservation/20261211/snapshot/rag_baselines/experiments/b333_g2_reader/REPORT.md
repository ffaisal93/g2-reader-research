# G²-Reader under the current local-reader evaluation protocol

> **Interpretation update: completed measurements; provisional method comparability.** These are results of our constrained local-reader adaptation. They should not yet support an unqualified claim about G²-Reader or reproduce its published score. The adapter clips online role prompts to 4,096 tokens and allows initial execution plus two refinements; the released code permits a 20,000-token trajectory and defaults to three refinements after initial execution. These and the embedding/retrieval changes need a method-fidelity and budget check. The completed scores and raw outputs are unchanged. Details: `COMPARABILITY_AUDIT.json`.

Same 2,271 questions, question-specific allowed documents, reader checkpoints and offline answer-quality judge as the current baselines. Graphs are built from MinerU source parses with each reader, three VLM evolution iterations, and fixed BGE-base-en-v1.5 embeddings. No published larger-reader summaries or graphs are reused.

The pinned G²-Reader graph evolution and planning/reasoning prompts are retained. Bounded graph model-format failures use upstream error placeholders or retain the previous node; failures are logged. Online DAG-format failures receive an empty answer and are scored, not discarded. Online answer decoding is greedy; DAG planning/refinement retains upstream temperature0.5, with recorded per-plan seeds that advance across retries. Native DAG plans use constrained JSON with the required XML tags added locally; DAG validation fixes the upstream node-order-dependent indegree reset; graph and DAG JSON use recorded temperature-0.7 retries only after malformed or truncated responses. The adapter enforces five total graph candidates per retrieval query (including neighbors), and permits three total planning rounds. Native fallback top10 and extra keyword retrieval are disabled to honor that declared budget. Graph text blocks exceeding 8,000 o200k tokens retain their first/last halves to fit the local 32k context; truncations are recorded. Up to 12 cropped images can appear in a call; per-image pixel cap is 1,003,520. This is a local-model adaptation, not the published Qwen3-VL-32B score.

| Reader | Graphs / 1,277 | QA / 2,271 | Strict | Factual | Complete | Avg3 | Mean online s |
|---|---:|---:|---:|---:|---:|---:|---:|
| q3 | 1277 | 2271 | 26.07 | 37.87 | 37.82 | 33.92 | 72.012 |
| q35 | 1277 | 2271 | 20.48 | 33.38 | 29.46 | 27.77 | 313.115 |
| gemma4_e4b | 1277 | 2271 | 49.71 | 63.50 | 63.94 | 59.05 | 175.034 |

Online time includes loading the allowed graphs, query embeddings, retrieval, planning, checking and answer generation; it excludes offline parsing/graph construction, model loading and explicit warmup. Offline graph generation can distribute calls across all eight identical reader servers on the node, with readiness/completion barriers; online calls remain on their assigned reader GPU. Document graph-build attempts are journaled separately in graph_attempts, including retries. These timings are not GPU busy time or energy. Source image crops missing from the published archive are reconstructed from the original PDFs and published MinerU coordinates; provenance is in image_recovery.

The completed graph audit verifies 1,277 documents and 43,325 nodes per reader, three evolution iterations, finite 768-dimensional embeddings, valid local links, and source-only construction. Recorded exhausted graph-response format failures (initialization plus evolution) are q3: 7,203, q35: 1, gemma4_e4b: 16. These use the logged upstream fallback behavior; source nodes remain available. See GRAPH_AUDIT.json.

Recorded online model-format failures: q3: 117, q35: 1, gemma4_e4b: 0. These empty answers remain in the evaluation denominator.

| Reader | Visual RAG | Text RAG BGE@7 | VisDoM BGE@7 | DR-V | DR-VT BGE@7 | SCOPE-C BGE@7 | G²-Reader |
|---|---:|---:|---:|---:|---:|---:|---:|
| q3 | 47.72 | 47.17 | 55.85 | 55.60 | 57.24 | 59.87 | 33.92 |
| q35 | 57.61 | 43.05 | 57.07 | 60.74 | 61.05 | 62.85 | 27.77 |
| gemma4_e4b | 43.05 | 51.52 | 62.84 | 43.95 | 53.05 | 64.63 | 59.05 |

Comparison is between complete systems with the same allowed document access and reader. Retrieved evidence granularity, total model calls and cumulative context differ. Baseline timing excludes the initial precomputed retrieval; G²-Reader online timing includes its retrieval.

