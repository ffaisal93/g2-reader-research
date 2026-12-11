# One reusable corpus Content Graph: Qwen3-VL-2B-Instruct

Phase: **complete**. Completed answers: 2271/2,271. One measured run per question.

Each model builds its own graph from the same source inventory. This run waits for the 32B shared-graph experiment. The remaining 12 model-method evaluations wait for this three-model suite.

One graph is built offline from all 1,277 documents. Graph construction receives no question or reference. For each online question, both similarity search and graph links are restricted to its existing allowed document pool. The generator receives only raw content from those permitted documents.

| Offline graph setup | Graphs | Strict % | Factual % | Complete % | Avg3 % | Mean online s | Recorded worker h |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adapted per-document graphs (B333) | 1,277 | 26.07 | 37.87 | 37.82 | 33.92 | 72.01 |  |
| Single corpus graph with matched online pools (B340) | 1 | 28.75 | 39.94 | 39.85 | 36.18 | 66.49 | 125.00 |

Recorded worker hours sum journaled processing attempts and merges, excluding server startup. Hard-killed attempts may lack a journal, so this is a lower bound. INGESTION_TIMING.json separately reports queue-inclusive elapsed graph-build time and Slurm-allocated GPU hours, including startup, idle time and interrupted jobs. Shared PDF parsing, smoke tests, QA and grading are excluded from graph-build measurements. Request latency and allocated GPU hours are not GPU busy time. Historical ingestion cells remain blank until accounting is verified.

This is a configuration comparison, not an isolated graph-size ablation. This run uses the same adapted online planner and limits, but distributed offline evolution reads a frozen snapshot per pass. B338 uses the author-code planner and different retrieval/context settings. Global offline descriptions and embeddings can incorporate cross-document context, including documents outside an online question’s pool. Raw online evidence remains pool-filtered.

Online timing: each question includes permitted-pool filtering, query embedding, retrieval, planning, evidence checking and answer generation. The first question in each worker also includes loading the shared index; later questions reuse it. Server startup, synthetic warmup, offline construction and grading are excluded. ONLINE_TIMES.csv preserves individual measurements; RESULTS.json reports mean, median and 95th percentile. Retrieval and generation components are nested in total online time and must not be added to it.

Artifacts: `MANIFEST.json`, `GRAPH_READY.json`, `INGESTION_TIMING.json`, `INGESTION_SLURM_ACCOUNTING.txt`, `ONLINE_TIMES.csv`, `STATE.json`, `FINAL_AUDIT.json`. Missing results stay blank.
