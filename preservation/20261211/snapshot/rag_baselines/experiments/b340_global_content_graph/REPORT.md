# One reusable corpus Content Graph: Qwen3-VL-32B-Instruct

Phase: **complete**. Completed answers: 2271/2,271. One measured run per question.

The old author-code evaluation is paused at the user’s request. Completed artifacts are preserved. This experiment takes priority over the 12 missing model–method evaluations.

One graph is built offline from all 1,277 documents. Graph construction receives no question or reference. For each online question, both similarity search and graph links are restricted to its existing allowed document pool. The generator receives only raw content from those permitted documents.

| Offline graph setup | Graphs | Strict % | Factual % | Complete % | Avg3 % | Mean online s | Recorded worker h |
|---|---:|---:|---:|---:|---:|---:|---:|
| Author-code question pools (up to 5 documents; paused) | 2,271 planned |  |  |  |  |  |  |
| Adapted per-document graphs (B337) | 1,277 | 60.06 | 67.90 | 76.18 | 68.05 | 150.00 |  |
| Single corpus graph with matched online pools (B340) | 1 | 61.82 | 68.47 | 78.16 | 69.48 | 149.95 | 301.53 |

Recorded worker hours sum journaled processing attempts and merges, excluding server startup. Hard-killed attempts may lack a journal, so this is a lower bound. INGESTION_TIMING.json separately reports queue-inclusive elapsed graph-build time and Slurm-allocated GPU hours, including startup, idle time and interrupted jobs. Shared PDF parsing, smoke tests, QA and grading are excluded from graph-build measurements. Request latency and allocated GPU hours are not GPU busy time. Historical ingestion cells remain blank until accounting is verified.

This is a configuration comparison, not an isolated graph-size ablation. B340 uses the B337 adapted online planner and limits, but distributed offline evolution reads a frozen snapshot per pass. B338 uses the author-code planner and different retrieval/context settings. Global offline descriptions and embeddings can incorporate cross-document context, including documents outside an online question’s pool. Raw online evidence remains pool-filtered.

Online timing: each question includes permitted-pool filtering, query embedding, retrieval, planning, evidence checking and answer generation. The first question in each worker also includes loading the shared index; later questions reuse it. Server startup, synthetic warmup, offline construction and grading are excluded. ONLINE_TIMES.csv preserves individual measurements; RESULTS.json reports mean, median and 95th percentile. Retrieval and generation components are nested in total online time and must not be added to it.

Artifacts: `MANIFEST.json`, `GRAPH_READY.json`, `INGESTION_TIMING.json`, `INGESTION_SLURM_ACCOUNTING.txt`, `ONLINE_TIMES.csv`, `STATE.json`, `FINAL_AUDIT.json`. Missing results stay blank.
