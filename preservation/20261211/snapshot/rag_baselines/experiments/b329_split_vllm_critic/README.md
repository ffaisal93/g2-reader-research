# Split SCOPE-C deployment pilot

The experiment changes the execution backend while retaining the B328 critic,
policy, role prompts, parsers, input images/text, output caps and thresholds.
There is no new model training or calibration.

## Stage 1: independent source-cache parity

Four predetermined questions per model. Compare critic outputs from the original
joint-reader source cache with outputs from an independently built source cache,
using exactly the same proposed answers. Promotion requires all quality and
ranking errors below 1e-5. All twelve questions passed with zero measured error.

The initial implementation uses the original HF generation preparation with
`max_new_tokens=1` to obtain the source cache. The one output token is discarded;
its work and cache copying remain charged. This avoids silently changing the
source-prefix semantics while testing the deployment split.

## Stage 2: four-question-per-model execution pilot

Eight questions were reserved in INPUTS.jsonl before outcome inspection. The
first execution stage uses only the first four (one per worker). The remaining
four are not automatically included. No full-benchmark claims follow from this
small technical panel.

Those first four entries are all FeTaQA questions because the existing cost
panel is stored in dataset blocks. This is an engineering smoke test, **not a
dataset-balanced quality panel**. Qwen3.5's metadata policy chooses SCOPE on all
four, so its early visual-only branch is not covered. A subsequent confirmation
must span all datasets and the applicable execution branches, with fixed
selection before inspecting its outcomes.

Each worker first executes the original native two-replica SCOPE-C and fusion,
then releases both models. On those same two GPUs, one vLLM generator serves all
generation roles and a separate HF worker holds the frozen source critic.
Four worker pairs occupy all eight devices on each of three model-specific nodes.

Both methods have per-input warmup. Compiled/fusion ordering is counterbalanced;
backend ordering is native first, split second and is **not counterbalanced** in
this initial engineering smoke test. A definitive speed test needs a subsequent
counterbalanced repeated collection after compatibility is established.

Warmup and measured requests use different vLLM `cache_salt` values (not prompt
text). Thus the measured request cannot reuse its own completed warmup KV
prefix. Calls within one actual method may share prefixes normally. This guard
was added before the first split output; it prevents repeated-question warmup
from manufacturing an unrealistic prefix-cache speed advantage.

SCOPE-C still decides before executing optional work. There is no teacher,
reference answer, cached model-answer lookup or benchmark correctness label in
the online procedures. The quality scorer may be used offline after collection.

## What will be reported

- Same-candidate critic score parity.
- Changed generated answers, outer actions and refinement decisions.
- Warm end-to-end wall time and allocated two-GPU seconds.
- Matched native and vLLM fusion controls.
- Independent correctness/factuality/completeness grading if answers change.

vLLM HTTP durations are service latency, **not measured CUDA busy time**. The
inherited partial CUDA fields cover only HF critic/prefill work and cannot be
compared with native total CUDA fields. Cold load, model staging and warmup are
separately excluded. No throughput, energy, or retained-quality claim is made
before its corresponding measurement.

The original historical/native result tables remain unchanged.

An ordinary whole-sequence LoRA scoring request is not automatically equivalent
to this trained critic. Its source prefix is encoded with the adapter disabled;
the adapter is enabled only for the verification suffix. The split HF worker
preserves that boundary. A future all-vLLM port must preserve it or explicitly
retrain and revalidate a different critic; simply attaching the same adapter to
every source token could change the trained scoring function.

## Serving profiles used in this smoke test

- All generators: same local base weights, BF16, eager execution, thinking off,
  same image/source identifiers and role-specific generation limits.
- Qwen3: up to four concurrent sequences, automatic prefix caching enabled.
- Qwen3.5: an initial variable-batch/hybrid-prefix-cache attempt did not repeat
  its greedy strings. The controlled retry uses one sequence and disables
  generator prefix caching. This identifies a stable serving profile without
  changing the trained policy. The checker still reuses its HF source cache.
- Gemma: up to four concurrent sequences and prefix caching, with an isolated
  generator-only Transformers5.14.1 / tokenizers0.22.2 compatibility overlay.
  The native trained critic environment is unchanged.

The container filename says v0.23.0; its runtime banner identifies
vLLM0.23.1.dev1+g9ddef7117.d20260901. This smoke test does not establish that
all three serving profiles have optimal throughput. They must be reported
explicitly rather than described as identical engine settings across families.

## Measurement correction after initial runs

An initial assertion required warmup and measured generated strings to be
identical. It caught a wording-only change in Gemma's fusion control and stopped
other workers. That assertion is retained for the native deterministic control;
split-serving string changes are now reported and both versions independently
graded. This applies to all changes, including any harmful ones; no answer is
selected using the teacher. It does not relax the numerical source-cache parity
gate or change the learned decision rules.

Fully executed native/split windows from the same question, host and allocation
are preserved even when another worker fails. Only incomplete windows are
recollected. Backends are never spliced across hosts. Historical failed attempts
and their diagnostic checks remain available in the logs and archived windows.
