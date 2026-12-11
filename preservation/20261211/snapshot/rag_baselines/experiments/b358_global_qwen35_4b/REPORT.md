# G²-Reader: Qwen3.5-4B

Phase: **complete**. Answers: **2271/2,271**. Graded: **2271/2,271**.

The model builds its own graph over 1,277 documents (43,325 raw nodes), followed by three synchronous evolution passes. Only raw parses are reused. Similarity retrieval and graph-neighbor expansion are restricted to each question’s allowed documents. The model, BGE encoder, prompts, context limits and graph/QA procedure match the existing Qwen3.5-2B shared-graph experiment, apart from the generator size. Each question runs once.

| Strict % | Factual % | Complete % | Avg3 % | Mean online s |
|---:|---:|---:|---:|---:|
| 49.85 | 58.74 | 63.58 | 57.39 | 195.48 |

Graph-build time is recorded separately in INGESTION_TIMING.json. Online time includes graph loading on the worker’s first question, pool filtering, query embedding, retrieval, planning, checking and answer generation. It excludes offline graph construction, server startup and grading. Global graph descriptions may incorporate cross-document context even though raw online evidence is pool-filtered.

Current graph coverage: 43,325/43,325 nodes in pass 3. Missing quality cells remain blank.

Graph build: 26.68 hours elapsed including queue; 223.58 allocated GPU hours.
