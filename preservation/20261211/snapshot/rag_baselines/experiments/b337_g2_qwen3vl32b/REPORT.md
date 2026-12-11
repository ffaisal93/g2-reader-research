# Qwen3-VL-32B-Instruct: constrained G²-Reader adaptation

Phase: **complete**

Graphs: 1277/1,277. Completed QA: 2271/2,271.

The same source pools, 3 offline graph-evolution iterations, BGE-base-en-v1.5 embeddings, 5 graph candidates/query, first/last 2,048 online prompt tokens and initial plan plus up to 2 refinement rounds are used as in B333. Graphs are newly constructed with Qwen3-VL-32B-Instruct; only original source parses are shared. The online generator receives no reference answers and uses no teacher.

Offline grading uses the unchanged anonymous Qwen3.5-27B correctness/factuality/completeness rubric. Scores stay pending until full generation and grading finish.

| Generator | Strict | Factual | Complete | Avg3 | Mean online s |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-32B-Instruct | 60.06 | 67.90 | 76.18 | 68.05 | 150.002 |

Mean online time includes graph loading, query embedding, retrieval, planning/checking and generation. It excludes offline graph building, model startup and warmup. Partial-run means are progress indicators, not final results. This is a constrained adaptation, not reproduction of the published larger-model score.

Smoke record: `SMOKE_PASS.json`. Protocol: `RUN_PROTOCOL.json`. Submissions: `STATE.json`.
