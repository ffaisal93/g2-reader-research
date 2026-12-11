# B87 routing taxonomy

This version reuses the finalized B86 planning labels, reassigns answer cardinality with
question plus reference-answer clarification, adds terminal operation, derives question form,
and records the exact historical B83 regex decision.

Cardinality and terminal operation each receive five independent Qwen3.5-27B votes. A label
requires a strict 3-of-5 majority. Predictions, routes, and evaluation scores are hidden from
the annotator.

All outputs and caches are stored under scratch or `/tmp`; no run data is written to home.
