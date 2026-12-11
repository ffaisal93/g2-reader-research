# Source-view diagnostic (training only)

64 deliberately hard training questions, one source paper each, selected because at least one Qwen joint draft failed a reference-based metric. This is not a benchmark score or a learned-router result. All readers are frozen; answer cap512, identical scoped text passages and bitmaps where applicable.

Removing the visual-priority suffix alone does not solve the problem across models. Independent text generation creates additional candidate answers: 10/6/3 strict repairs unique relative to both joint-source variants for Qwen3/Qwen3.5/Gemma E4B, respectively. The corresponding primary scores, harms, source audits and oracle ceilings are in RESULTS.json. Oracle scores do not describe a deployable selector.

These counts are noisy teacher-graded diagnostics. PRIMARY_CONSISTENCY_CAVEAT.json records a Qwen answer explicitly naming AMS while its grading rationale says it does not, and two Gemma paraphrases receiving contradictory judgments about QQP/Quora. No primary labels or benchmark tables were changed. Source judgments also remain imperfect, separate evidence. A policy must be assessed prospectively and source-audited; these numbers cannot establish a quality win.

The next controlled test (B276) compares observed candidates with original source context and tests whether retaining the earlier assistant answer history causes anchoring. This changes the information available for selection, instead of fitting another forecast of an unseen correction. The cache mechanism and timing are separately validated.
