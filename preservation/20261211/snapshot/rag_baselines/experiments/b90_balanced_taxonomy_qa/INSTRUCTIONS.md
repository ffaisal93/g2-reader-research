# B90 balanced taxonomy QA construction instructions

## Objective

Create two new, evidence-grounded QA datasets:

- `train`: 1,500 records generated only from the existing training document/page pool.
- `eval`: 1,500 records generated only from the existing evaluation document/page pool.

Use Qwen3.5-27B as the generator and independent validator. Preserve source provenance,
realistic wording, answer grounding, and document-level isolation. Do not copy an existing
question or move an evaluation document into training.

## Non-negotiable acceptance criteria

1. Exactly 1,500 records and 1,500 unique question IDs in each split.
2. Exact marginal quotas:
   - planning: 375 each for `single_hop`, `bridge`, `parallel`, `compositional`;
   - cardinality: 500 each for `single`, `pair`, `multiple`;
   - question form: 500 each for `wh_question`, `declarative_request`, `yes_no_question`;
   - operation: 215 each for two labels and 214 each for the other five labels, with the
     extra two assigned to different labels across train and eval.
3. No canonical document, source page, page-image hash, or normalized question overlap
   between generated train and eval.
4. Every answer component must have cited visible evidence from the assigned source pages.
5. Every accepted question must match its assigned taxonomy contract.
6. No near-duplicate generated questions within or across splits.
7. No unresolved validation failures.
8. Final integrity report status must be `PASS`.

## Taxonomy

### Planning structure

- `single_hop`: one direct retrieval or reasoning step.
- `parallel`: independent facts are combined once; no fact locates another fact.
- `bridge`: an intermediate result determines the next retrieval.
- `compositional`: at least three connected steps, or bridge reasoning followed by another
  calculation, comparison, aggregation, or conclusion.

### Answer cardinality

- `single`: one independently gradable final item.
- `pair`: exactly two independently gradable final items.
- `multiple`: three or more items or an explicitly open list.

### Terminal operation

- `retrieval`
- `comparison_selection`
- `arithmetic`
- `counting_aggregation`
- `verification`
- `explanation`
- `mixed`

### Question form

- `wh_question`
- `declarative_request`
- `yes_no_question`

## Procedure

### 1. Inventory and isolate sources

1. Parse the B39/B40/B47 training records and complete1514 evaluation records.
2. Resolve every record to canonical document IDs, page paths, page hashes, and any available
   extracted page text.
3. Audit document and page overlap. Assign any shared source exclusively to evaluation and
   exclude it from the training pool.
4. Write immutable train and eval source manifests before generation.

### 2. Build target specifications

1. Generate 1,500 target taxonomy tuples for each split with exact marginal quotas.
2. Use only feasible combinations. Avoid structurally contradictory tuples.
3. Require useful intersection coverage, including bridge-single, bridge-comparison,
   bridge-arithmetic, parallel-pair, compositional-mixed, pair-explanation,
   multiple-counting, and yes/no-verification.
4. Distribute target tuples across datasets, documents, and pages. Cap repeated use of one
   source document and prohibit identical source-page combinations for paraphrase variants.

### 3. Generate candidates with Qwen3.5-27B

1. Give the teacher the target taxonomy, source pages, page identifiers, and strict schema.
2. Require a natural question, concise reference answer, one evidence record per answer item,
   explicit reasoning steps, and relevant page IDs.
3. Instruct the teacher not to mention page numbers unless a normal benchmark question would.
4. Generate more candidates than required so filtering does not weaken the quotas.
5. Use deterministic per-record seeds with moderate generation temperature for diversity.
6. If the first output is malformed, use one schema-repair turn; otherwise reject it.

### 4. Validate independently

For every candidate, run independent Qwen3.5-27B validation that checks:

1. the question is answerable from the supplied pages;
2. the reference answer is fully supported and contains no unsupported claim;
3. every requested answer component is present;
4. planning, cardinality, operation, and form match the assigned contract;
5. evidence citations point to the correct source pages;
6. distractors do not supply a conflicting answer;
7. wording is natural, specific, and free of generation artifacts;
8. the question is not answerable from wording or common knowledge alone.

Reject failed candidates. Preserve generator output, validator output, seeds, prompt hashes,
and model metadata for auditing.

### 5. Diversity and deduplication

1. Reject exact normalized question duplicates.
2. Reject high lexical or embedding similarity unless the underlying reasoning and answer are
   materially different.
3. Enforce diversity across datasets, documents, pages, entities, numeric/non-numeric answers,
   question openings, and answer lengths.
4. Reject template-like repetition and simple entity substitutions.

### 6. Exact quota selection

Use integer optimization to choose 1,500 accepted candidates per split while satisfying all
marginal quotas exactly and maximizing validation score and source diversity. Never fill a quota
with a failed or duplicated record.

### 7. Final audit

Verify:

- counts and unique IDs;
- exact taxonomy marginals;
- valid labels and answer counts;
- document/page/question isolation;
- evidence-path existence and hashes;
- zero unresolved validation failures;
- diversity statistics and source-use caps;
- reproducible configuration and artifact hashes.

Write `train.jsonl`, `eval.jsonl`, `SOURCE_AUDIT.json`, `QUOTAS.json`, `VALIDATION.json`,
`SUMMARY.json`, and a concise `REPORT.md`. The task succeeds only when `SUMMARY.json`
reports `PASS`.

## Frontier execution

- Maximum concurrency: ten jobs.
- Each job: one Frontier node with eight GPUs.
- Serve one tensor-parallel Qwen3.5-27B instance per node and keep all eight GPUs occupied.
- Shard generation and validation independently across the ten jobs.
- Cache atomically per target ID so every job is restartable.
- Store caches and outputs under scratch or node-local `/tmp`, never the home filesystem.
- Begin with a short smoke test that checks multimodal/text source loading, JSON schema,
  grounding, and validation before submitting the full array.
