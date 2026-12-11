# B86 complete1514 taxonomy

Qwen3.5-27B independently assigns two reference-backed taxonomies to every frozen
`complete1514` question:

- planning structure: `single_hop`, `parallel`, `bridge`, `compositional`
- required answer cardinality: `single`, `pair`, `multiple`

Each taxonomy receives five independent low-temperature votes. A final annotation requires
a strict 3-of-5 majority. Questions without a strict majority are written to
`results/NEEDS_ADJUDICATION.jsonl` rather than resolved with an arbitrary tie break.

The completed run produced strict majorities for 1,507 of 1,514 questions. A separate
deterministic, question-only Qwen3.5-27B pass adjudicated the seven remaining questions.
The original votes and pre-adjudication output are preserved. The final deliverable is
`results/taxonomy.jsonl`; `results/SUMMARY.json` and `results/VALIDATION.json` contain the
aggregate counts and integrity checks.

The jobs receive only question text. Reference answers, model predictions, routes, and
evaluation results are unavailable to the taxonomy judge. If a first response violates its
schema, the client performs one format-repair turn in the same conversation, then fails rather
than silently accepting malformed output.
