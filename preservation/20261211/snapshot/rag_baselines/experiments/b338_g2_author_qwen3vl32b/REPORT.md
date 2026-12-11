# Original-author-code Qwen3-VL-32B-Instruct run

Phase: **native_graph_and_qa**

Question memories: 335/2,271. QA: 334/2,271, one measured run each. Saved first-run answers: 334/2,271.

| Run | Strict | Factual | Complete | Avg3 | Mean online s |
|---|---:|---:|---:|---:|---:|
| g2_author_run1 | pending | pending | pending | pending | 171.954 |

The author checkout remains unmodified: True. Runtime configuration supplies local endpoints, paths and shared question IDs. The wrapper initializes the embedding client missing from the release and points tokenization to the verified local cache; upstream algorithm functions remain unchanged. Per explicit user choice, only the first measured run is evaluated; prior extra repetitions are archived and excluded. The run uses the same 2,271 questions, local BGE and local Qwen3.5-27B judge as our comparison; this is not an exact reproduction of published OpenAI-embedding/GPT-4 scores. Native graph building, five-document CSV selection, keyword retrieval, prompt truncation/tokenizer, XML plan parsing, DAG validation, decoding, refinement stopping and output extraction are preserved. The released evolution signature mismatch is also preserved and logged rather than silently repaired. Native runtime exceptions are retained as empty scored answers.
