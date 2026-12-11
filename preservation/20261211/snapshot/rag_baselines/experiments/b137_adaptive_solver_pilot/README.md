# Adaptive solver and early-exit pilot

This experiment has two separate goals: improve evidence-dependent solver choice and reduce unnecessary planning after a cheap visual draft.

- Models: Qwen3-VL-2B, Qwen3.5-2B, Gemma-4-E4B; no adapter training in this first pilot.
- Development: 128 previously observed training-source questions. They are explicitly development data now.
- Confirmation: 96 new document groups, with no shared relevant-image hashes. Confirmation outcomes do not enter fitting, policy-alternative selection, regularization selection, or early-exit threshold calibration.
- Inputs: same per-model direct draft, visual notes and textual notes across policies. The local OCR corpus is expanded without using reference answers, and all textual notes/final outputs are regenerated against that shared corpus. This is not a full-benchmark result.

## Comparisons

1. Fixed preserving, evidence-first, conservative, unanchored synthesis and adaptive-editing solvers; same512-token answer cap.
2. A learned policy chooser using question/draft/visual/text notes before a single final solver call. Six generative calls total, plus small feature/gate compute.
3. A learned selector of two completed answers, preserve versus a development-selected alternative. Seven generative calls total, plus feature/gate compute.
4. A cheap early gate using **only question and direct draft**. It returns the draft or escalates to the fixed adaptive pipeline. Expected logical generative calls are1+5×escalation fraction, excluding feature extraction.

Outcome-regression heads use either sparse TF-IDF features or frozen110M BGE representations, selected through source-grouped development cross-validation. The 27B model supplies offline reference-conditioned judgment labels only; it is not deployed. All primary model choices, alternatives, regularization and thresholds are serialized under `frozen/` before the confirmation outcomes are audited. Per-question confirmation actions are saved before reading their labels.

Policy design was motivated by prior benchmark diagnostics. The new fitting and calibration procedure is training-source-only; this does not make the entire historical method development benchmark-blind.

## Artifacts

- `PROTOCOL.json`: pre-generation decisions and success checks.
- `MANIFEST.json`: source split, corpus and token budgets.
- `PRIOR_DEVELOPMENT_HEADROOM.json`: oracle room in the old three-policy development outputs; not a deployable result.
- `WORKFLOW_STATE.json` and `logs/workflow.log`: bounded Slurm retries, at most20 total user jobs.
- `PROGRESS.json`: label and embedding counts.
- `frozen/`: learned heads and locked calibration choices.
- `decisions/`: held-out routing decisions, recorded before outcome lookup.
- `RESULTS.md` / `RESULTS.json`: generated once all inference, labels and fits are complete.

Generation and grading are sharded into15-minute one-node/eight-GPU jobs. Cached selected-answer evaluation estimates routing quality and logical call savings, not measured end-to-end latency. No existing deployment or full-benchmark table is modified by this pilot.
