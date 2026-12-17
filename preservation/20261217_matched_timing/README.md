# December 17 matched timing update

Status: full measurement in progress. The startup repair and five-model GPU smoke tests have passed; this folder is not yet a completed timing result.

Restore the [December 11 base archive](../20261211/docs/REPRODUCE.md), then copy `overlay/rag_baselines/` over the recovered `rag_baselines/` tree. The overlay adds the actual cached `cl100k_base` and `o200k_base` tokenizer files and verifies their integrity without network fallback.

The full panel uses all nine methods on the same 64 questions for five generators. All methods for a question must use the same worker and warmup; partial measurements from a different worker are discarded and recomputed. Initial retrieval and setup remain outside the common answer-stage clock; subsequent retrieval, generation and source checking are timed. Original full-benchmark quality labels and scores are preserved.

The paper's main comparison is compact and transposed, with baselines and proposed approaches grouped separately. Dataset details remain in the appendix. Audited matched times will be placed below scores after the full panel completes.
