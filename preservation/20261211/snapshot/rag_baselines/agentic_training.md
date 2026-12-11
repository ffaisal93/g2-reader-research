# Codex instructions: train a 2B document evidence agent

## Objective and authority

Implement a reproducible pilot that trains one shared 2B vision-language model to locate evidence, formulate atomic reading requests, transcribe evidence into precise natural language, and reason to a complete answer.

The pipeline starts AFTER the existing frozen retriever has returned its pages/chunks. Keep those inputs and their order fixed for paired experiments. The main question is whether training these steps improves factuality and completeness over the existing direct-answer reader.

Treat this file as the implementation request. Inspect the repository, implement the data pipeline, validation, model configurations, tool environment, and evaluation. Run smoke tests and the pilot when the necessary data, compute allocation, and checkpoints are available. Use existing authorized cluster access; do not create paid resources or submit unrestricted large jobs. If cluster access is unavailable, prepare runnable jobs and report the exact missing prerequisites. Never fabricate results.

Preserve existing code, checkpoints, datasets, and results. Put this experiment in a separate directory and keep all paths configurable.

## Context

The current B47 reader is based on Qwen3-VL-2B and answers questions from five retrieved page images. Its preliminary audit found binding, operation, question interpretation, and completeness failures despite relevant evidence often being available. Earlier planning systems sometimes improved completeness while harming factuality. Therefore, measure regressions on initially correct examples as well as gains on failures.

One diagnostic case concerns mSynC versus ELMo-transformer probe results. Both models can select a nearby wrong table; the reader may also copy a prose or instruction number instead of comparing cells. This case motivates the design, but it is development data and cannot establish general effectiveness.

Available hardware was described as four nodes, each with eight AMD GPUs with 64GB per GPU. Do not infer the GPU architecture, ROCm compatibility, available allocation, or runtime from memory capacity. Discover these before configuring distributed training.

## Intended pipeline

```text
Original question
    -> evidence-location question
    -> select evidence location in retrieved pages
    -> crop if needed
    -> atomic reading questions, when needed
    -> precise natural-language evidence notes
    -> reasoning and final answer
```

Use one shared checkpoint and shared weights. Task tags are ordinary prompt text initially; they do not imply separate models, adapters, or newly registered tokenizer tokens. Multiple inference turns reuse the same model. This is NOT a claim of one-call inference.

Only stages that inspect page images/crops require visual inputs. Text-only stages may use the same VLM without images. If a tool returns an image, insert it into the actual multimodal conversation; a text placeholder does not count as observing it.

## Task definitions

| Tag | Input | Supervised output |
|---|---|---|
| `<SEARCH>` | Original question | Evidence-location question preserving entities, scope, conditions and source clues |
| `<LOCATE>` | Original question, location question, candidate pages/chunks | Source IDs and relevant table/figure/text region; missing or ambiguous status if appropriate |
| `<ASK>` | Original question and selected evidence | Minimum necessary atomic reading questions, or one request when decomposition is unnecessary |
| `<GROUND>` | Reading question and selected raw evidence | Concise factual evidence note with source address |
| `<SOLVE>` | Original question and all evidence notes | Reasoning/computation and complete final answer |

`<SEARCH>` rewrites the evidence need; it does not execute corpus retrieval. Do not invent an unspecified baseline, dataset, year, table ID, or answer candidate. The original question remains available throughout the pipeline so early omissions can be detected.

Grounding targets must preserve labels, values, units, conditions, directions and uncertainty. Report visible qualitative descriptions as well as numerical facts when relevant. Grounders transcribe the source; comparison, counting, inference and aggregation belong to `<SOLVE>`. A conclusion explicitly stated in the source can be transcribed with attribution.

For count, ranking, maximum/minimum or universal questions, collect the entire eligible comparison set. Do not supply only winning rows. Include enough surrounding headers/legends to bind each value correctly. Do not force every qualitative question into a numeric operation.

## Illustrative example

```text
Question:
Out of the probe tasks, how many show better performance with mSynC
than baseline ELMo-transformer embeddings?

<SEARCH>
Where are the linguistic probe scores for mSynC and
ELMo-transformer reported?

<LOCATE>
Page 4, Table 3. Table 2 reports downstream tasks.

<ASK>
For each probe, what are its name and the scores for both models?

<GROUND>
In Table 3, ELMo-transformer scores 92.18 and mSynC scores
96.89 on chunking.
[Continue with ALL eligible probes, each with paired scores and source.]

<SOLVE>
Compare the paired scores using the metric direction, then count
the improvements. Return the count requested by the original question.
```

The bracketed line is explanatory, not a valid training target. Obtain and validate the complete source before producing this example. The diagnostic packet reports a conflict between the question's stated task count and the paper's table/prose; retain that ambiguity in metadata and inspect eligibility. Do not silently omit rows to force a reference answer.

## 1. Preflight and manifest

Locate the actual B47 checkpoint, base checkpoint, frozen page cache, questions, training splits, evaluation scripts, model clients, and previous source-verification artifacts. Record:

- checkpoint paths and hashes; software commits and dependency versions;
- GPU model, ROCm, PyTorch, distributed backend and inference support;
- input image resolution, visual token limits, prompts and decoding settings;
- document IDs, split hashes, candidate page IDs/order and image hashes;
- training seeds, job commands, optimization and resource settings.

LLaMA-Factory is a candidate SFT backend. A ROCm-compatible verl deployment is a candidate agent-RL backend. UniDoc-RL provides relevant environment patterns. Inspect their actual versions and interfaces before adapting them. Do not assume its bundled code supports Qwen3-VL-2B or the available AMD hardware unchanged.

References:
- https://github.com/hiyouga/LlamaFactory
- https://github.com/deepglint/UniDoc-RL
- https://verl.readthedocs.io/en/latest/amd_tutorial/amd_quick_start.html

## 2. Create a small, leakage-controlled pilot

Start with approximately 300 training, 50 validation, and 100 evaluation questions if the available training corpus supports these sizes. Freeze IDs before comparing arms. Split by document, including related document versions. Never train on benchmark test questions or use their references to generate training trajectories. If existing development failures are used, label them as development permanently.

Cover direct lookup, comparison/counting, multi-part questions, chart/diagram interpretation, qualitative explanation, and cross-page aggregation. Include currently correct retention cases and evidence-absent cases. Report subset counts; do not claim this pilot estimates full benchmark performance.

Use a stronger teacher offline to propose complete trajectories using the same candidate pages. The teacher receives the original question and actual images. Save its model identity, raw output, prompts and verification provenance. Do not treat teacher output or benchmark references as automatically correct.

Each record must retain:

```json
{
  "id": "example_id",
  "document_ids": ["doc_id"],
  "question": "original question",
  "candidate_pages": [{"id": "p4", "image": "path", "sha256": "hash"}],
  "location_question": "where is the required evidence?",
  "locations": [{"page_id": "p4", "object": "Table 3", "bbox": null}],
  "reading_questions": ["atomic evidence request"],
  "evidence_notes": [{"request_id": 0, "text": "visible facts", "sources": ["p4/Table 3"]}],
  "operation": null,
  "answer": "verified complete answer",
  "verification": {"status": "pending", "method": "", "reviewer": ""}
}
```

Support multiple locations and statuses `SUPPORTED`, `PARTIAL`, `NOT_FOUND`, and `AMBIGUOUS`. Partial evidence must be retained; do not equate uncertainty with deleting usable facts.

Verify candidate IDs and crop coordinates mechanically. Check numerical transcription against independently available source cells/OCR when reliable; reconcile disagreements against pixels. Validate semantic notes and task coverage with source-aware review. For the pilot, manually audit evaluation labels and ambiguous training targets. Record automatic checks separately from semantic verification.

## 3. Implement the tool environment

Provide deterministic tools:

```python
inspect(page_id)                 # returns an existing candidate page
crop(page_id, bbox)               # returns the specified image region
calculate(operation, operands)   # restricted supported calculations
```

Define a single bbox convention, preferably normalized `[left, top, right, bottom]` coordinates in `[0,1]`. Validate bounds and record any conversion to pixels. Coordinates must be proposed by the model or resolved from a real layout catalog. There are no oracle `table_3_bbox` values at inference unless a fixed parser supplied them for every arm.

Crop around labels, headers, legends and units as well as values. Cache crops and page observations. Reject invalid actions with a tool error that the agent can recover from. Calculate using a restricted function registry, not arbitrary `eval`.

Set pilot caps on turns and output tokens, log limit hits, and use identical applicable limits across trained agent arms. These caps prevent runaway jobs; a limit hit is a reported failure state, not missing evidence.

## 4. Train individual tasks with SFT

Create separate task examples and mix them in one training run using the shared model. Start with ordinary supervised token loss on assistant targets. Task-specific weights can balance unequal token lengths. Do not claim token SFT alone provides region-contrastive or permutation-invariant training.

Initial recipe: BF16 LoRA on the language model, with vision encoder frozen. Inspect existing B47 adapter/merge status before adding new adapters. Use gradient checkpointing and small microbatches. Avoid assuming CUDA-specific quantization or attention kernels work on AMD. Select learning rate and mixing on validation data only.

Grounding curriculum: correct crop -> full page -> actual five-page input. Keep full-context examples during later stages so the model learns distractor resistance. Freeze image resolution within an ablation.

Add difficult examples involving nearby tables, adjacent rows/columns, wrong panels, comparison polarity and absent evidence. For a wrong region, mark whether the requested evidence is truly absent; a distractor does not make the entire five-page input `NOT_FOUND` when the correct region remains visible.

Include paired nuisance instructions with different irrelevant numbers but unchanged evidence targets. Any edited image/value must have updated evidence and answer labels. Split all related variants together.

Retain original reader examples during training. Record task counts and assistant-token proportions, rather than adopting an arbitrary mixture as a proven optimum.

## 5. Train complete agent conversations

Convert verified trajectories to the backend's supported multi-turn tool-call format. Add a small orchestrator that exposes allowed tools and termination. The model learns action choice and sequencing through the conversation examples, not through task tags alone.

Compute loss on assistant actions, evidence notes and final answers. Mask user prompts, page observations, tool outputs, padding, and image placeholders according to the backend's supported multimodal handling. Verify masks on several decoded examples before training.

Next collect the student's own trajectories. Review wrong selections, incomplete reading requests, misread notes, and omitted final fields. Add corrected continuations based on the ACTUAL observed context. If the context cannot support an answer, correct the action to inspect another available source; do not insert unsupported gold facts. Mix these recovery examples with clean demonstrations and direct-answer retention examples.

## 6. Pilot comparisons

Run the same sealed evaluation inputs for:

1. B47 direct answer: existing baseline.
2. B47 plus answer-only SFT on the pilot records.
3. Task-tag multitask SFT, executed through the fixed stage pipeline.
4. Complete-trajectory SFT, executed as the agent.

Use identical training questions and verified answers for trained arms. Record extra trajectory target tokens and GPU time; report both fixed-example results and, where affordable, an answer-only control matched on training-token budget. Run multiple seeds for the selected comparison after the initial smoke run.

Measure final factuality, completeness, strict correctness, unsupported claims, and paired gains/regressions. Also measure evidence-location accuracy, reading-request coverage, evidence-note value/binding accuracy, note coverage, conditional solve accuracy given correct notes, end-to-end latency, model turns, tool calls, token counts and GPU time.

Keep gold-region and gold-note runs as labeled diagnostic upper bounds. They must not replace the main predicted-location/predicted-note evaluation. Hide checkpoint identity from reviewers and give source-aware judges the actual evidence. Audit judge disagreements manually. Bootstrap over original question/document groups, never treat paraphrase variants as independent questions.

Predeclare a practical acceptance rule before evaluation: the trained agent should improve strict correctness without a material factuality regression, preserve most initially correct answers, and justify its measured latency increase. Choose numerical margins on validation data and keep them fixed. A tiny pilot establishes feasibility, not publication-level significance.

## 7. Optional RL after the SFT gate

Only proceed when tool execution is stable and verified SFT trajectories improve the intended stages. Sample several trajectories per question and use GRPO with observable rewards for answer correctness, requested-part coverage, evidence locations, and supported evidence notes.

Final-answer reward is an outcome signal; do not claim it proves intermediate grounding. Stage rewards require actual labels or calibrated verification. Use exact arithmetic rewards where appropriate; semantic evidence support needs source-aware evaluation. Avoid rewarding length, fabricated citations, or abstention indiscriminately. Keep an initially correct retention set and test for reward hacking with irrelevant-number and distractor variants.

Freeze the retriever and reward rubric. Compare trajectory SFT against trajectory SFT plus RL using the same held-out questions. Record rollout budgets and GPU hours. Scale from one validated node to additional nodes only after the actual model/ROCm/tool stack completes a train-save-reload-rollout smoke test.

## Deliverables

- A manifest and frozen split lists with hashes.
- Verified data records plus task and complete-conversation converters.
- Unit checks for source IDs, crops, tool behavior and loss masking.
- Configurable SFT, inference and optional RL launchers.
- Raw trajectories, final predictions, per-stage errors and resource logs.
- A short comparison report explaining gains, regressions, and the next decision.

Implement the SFT pilot first. Do not add a second model, a new retriever, or a complex global reflection loop as part of this experiment. The first result must establish whether the shared 2B model learns useful evidence acquisition and aggregation from these trajectories.
