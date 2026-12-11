# B75 Frontier Qwen3-VL-32B Evidence-Data Instructions

Date: 2026-10-19

## Objective

Create high-quality evidence-description SFT data for a smaller visual-language
model. Use `Qwen/Qwen3-VL-32B-Instruct` as the visual teacher on Frontier. The
student should learn to inspect five retrieved pages and describe the evidence
needed by a separate answer reasoner. It should not learn to emit the final
answer for questions requiring arithmetic, counting, option selection, or
other derived reasoning.

Do not use PaperTab for training or label generation. PaperTab remains strictly
evaluation-only.

## Input data

The copied dataset should be located at:

```text
/lustre/orion/lrn088/scratch/faisalf/rag_baselines/sft_1000
```

It contains 1,100 examples:

- 1,000 training examples: 200 each from FeTaQA, QASPER, SciGraphQA,
  SlideVQA, and SPIQA.
- 100 validation examples: 20 from each dataset.
- Five images per example, including relevant pages and distractors.

Use `manifest.jsonl` as the canonical source. Its image paths still contain the
old Maxtox prefix. Remap paths in memory as follows:

```text
OLD=/mnt/maxtox-nfs-student/zff/generate_data/evidence_family_training/data/sft_1000
NEW=/lustre/orion/lrn088/scratch/faisalf/rag_baselines/sft_1000
```

Before inference, verify that all remapped paths exist. Do not silently omit or
reorder images.

## Model and compute

Use:

```text
Qwen/Qwen3-VL-32B-Instruct
```

Use BF16 rather than the local FP8 checkpoint. Run across enough Frontier GPUs
to hold the model safely, preferably tensor parallelism across four or more
visible ROCm devices. Use deterministic decoding with temperature zero and
thinking disabled. Preserve full useful image resolution while remaining
within the model context limit.

Store model caches and generated artifacts under the project scratch area, not
the home directory.

## Required generation pipeline

For every example, perform two visual passes.

### Pass 1: blind evidence extraction

Show the teacher:

- the question;
- the five page images in their original order; and
- no reference answer.

Ask it to extract the precise visible facts needed to answer the question. It
must identify the relevant page or evidence block and ignore distractors.

### Pass 2: gold-guided correction

Show the same teacher:

- the question;
- all five images;
- the Pass 1 description; and
- the reference answer from the manifest, explicitly marked as verification
  information rather than evidence.

Ask it to correct omissions or bindings only when the correction is visibly
supported by the supplied pages. The reference answer must never be treated as
visual evidence. If the pages cannot support the answer, mark the example
`reject` instead of inventing evidence.

Do not use a text-only model as the sole grounding verifier because it cannot
inspect pixels. A text model may improve wording only after the 32B visual
teacher has verified the evidence.

## Target description

The accepted final label must use exactly this two-line format:

```text
evidence: [one coherent natural-language evidence description]
reference: [visible table, figure, panel, or page locator]
```

Replace the bracketed guidance with content; do not include the brackets. Aim
for 250–350 evidence tokens under the Qwen3 tokenizer when the pages contain
enough relevant detail. A shorter or longer description is acceptable when it
is complete and grounded; do not add repetition, filler, or irrelevant facts
to reach the preferred length, and do not omit relevant evidence merely to
stay below it. Length alone is not a rejection reason. The
reference line must identify the visible table, figure, panel, or page number.
If no printed locator is visible, identify the supplied image number and a
visible title or section heading. Count only the evidence text toward length.

The description must:

- explain what information the question requires;
- identify only the relevant supplied page or evidence block;
- decompose multi-part or multi-hop questions into the smallest necessary
  subquestions;
- state the visible evidence for each subquestion one by one;
- preserve entity, row, column, panel, date, unit, and comparison-direction
  bindings;
- describe how the facts connect without performing the final derived
  operation;
- mention conflicts, ambiguity, or missing evidence; and
- state whether the visible evidence is sufficient.

Use normal prose for the evidence text. The two required labels above are the
only field labels allowed in the final training label; do not use JSON or
bullets.

For derived questions, never calculate a difference, total, count, percentage,
ranking, selected option, or inferred conclusion. State only the visible input
facts. For direct-extraction questions, the requested fact may appear naturally
because it is itself the evidence.

The final description must not mention the reference answer, gold answer,
verification pass, teacher, prompt, or training process.

## Teacher prompt

Use this core instruction for the final visual correction pass:

```text
Create a grounded natural-language evidence description for a separate answer
reasoner. Inspect all five supplied pages, select only evidence relevant to the
question, and ignore distractors. Decompose a multi-part or multi-hop question
into its smallest necessary subquestions and state the visible evidence for
each subquestion separately in prose. Preserve exact entity, row, column,
panel, date, unit, and comparison-direction bindings. The supplied reference
answer is only a consistency check and is not evidence; never invent or alter
page content to match it. If the visible pages do not support the answer, reject
the example. For derived questions, stop after stating the source facts and do
not perform arithmetic, counting, option selection, or inference. Return exactly
two lines, replacing the bracketed guidance and omitting the brackets:
evidence: [one coherent natural-language description, preferably 250 to 350 Qwen3 tokens]
reference: [visible table, figure, panel, or page locator; if no printed locator
is visible, give the supplied image number and a visible title or heading]
Count only the evidence text toward length. Prefer 250 to 350 tokens when the
visible relevant material supports that detail, but accept complete grounded
descriptions outside that range. Reject an output for generation length only
when it is unfinished or truncated. If the example is
unsupported or ambiguous, return `evidence: reject` on the first line and
explain the reason and relevant image or page locator on the second line
beginning `reference:`.
```

## Smoke test before full generation

First generate 25 examples: five deterministically selected examples per
dataset. Include direct extraction, arithmetic, comparison, multi-hop, chart,
and distractor-heavy cases where available.

Do not launch the full 1,100-example job until the smoke test satisfies all of
these gates:

- zero missing images;
- zero truncated generations;
- zero PaperTab examples;
- every accepted description is complete and grounded; descriptions outside
  the preferred 250–350 Qwen3-token range are flagged for audit rather than
  rejected;
- no derived final-answer leakage;
- no facts copied from irrelevant retrieved pages;
- all numeric values and labels are visibly grounded;
- correct polarity and row/column binding; and
- at least 23 of the 25 samples pass manual grounding review.

Save the exact prompts, raw Pass 1 output, raw Pass 2 output, token counts,
finish reasons, rejection reasons, model revision, decoding parameters, and
image paths for auditing.

## Output layout

Write outputs beneath:

```text
/lustre/orion/lrn088/scratch/faisalf/rag_baselines/b75_qwen3vl32b_evidence_teacher_v1
```

Use this structure:

```text
smoke/
  records/
  REVIEW.md
full/
  records/
sft/
  train.jsonl
  validation.jsonl
AUDIT.json
```

Each raw record must contain:

```text
family_id
dataset
split
question
remapped image_paths
reference_answer (audit only)
blind_description
final_evidence_description or rejection
token_count
finish_reason
teacher model and revision
prompt hashes
```

The final SFT records must contain only:

```text
system instruction
five page images
question
assistant evidence description
```

Never place the reference answer in the student system message, user message,
or assistant evidence label as verification metadata. Retain the original
train/validation split. Exclude rejected examples rather than forcing a label.

## Final audit

`AUDIT.json` must report:

- source and accepted counts by dataset and split;
- rejection counts and reasons;
- image-missing count;
- token-length distribution;
- derived-answer leakage count;
- truncated-output count;
- exact model identifier and revision;
- hashes of the source manifest, prompts, and final SFT files; and
- `papertab_records: 0`.

Stop and report the smoke-test outputs before generating the full dataset.
