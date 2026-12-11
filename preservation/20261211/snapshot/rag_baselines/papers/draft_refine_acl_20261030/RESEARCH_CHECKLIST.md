# Evidence needed for a strong ACL submission

## Central questions

Follow the user's outline: transfer of planning methods, draft refinement and cost, task-specific tuning, and learned adaptation across small multimodal readers. Explain results with measured evidence and preserve negative findings.

## Submission-critical work

1. **Untouched evaluation:** freeze prompts and settings, then evaluate documents/sources not used for method diagnostics. Existing benchmark scores are exploratory development evidence. Audit source-document overlap, not only exact question strings.
2. **Matched controls:** compare against direct answers with comparable token/compute budgets; fusion with matched evidence requests and budgets; a standard draft-and-revise baseline; and a version that replaces the draft rather than preserves it. Separate retrieval-query effects from editor-policy effects.
3. **Paired uncertainty:** report confidence intervals and repair/harm transitions from aligned per-question outputs. Prefer document-grouped resampling where source identities permit it. Pre-specify primary metrics and account for multiple tested variants.
4. **Judge validation:** independently audit a blinded, stratified sample with human annotators and a second judge. Quantify disagreement and reference insufficiency. A single reference-conditioned judge is not proof of grounded faithfulness.
5. **Cost:** measure total input/output tokens and latency on a fixed serving setup. Distinguish logical calls, dependency rounds, wall-clock latency and total compute. The 4B-versus-9B comparison changes both calls and evidence modality.
6. **Mechanism audit:** label wrong localization, omitted fact, unbound chart/table value, unsupported correction and omission of requested answer parts. Use real examples and paired counts, not invented cases or causal interpretations of unmatched pipelines.
7. **Cross-family robustness:** investigate Gemma template echoes and InternVL repetition. Keep the corrected Ministral parser result. Do not report implementation failures as clean reasoning-performance gaps.
8. **Fine-tuning:** fully specify Qwen3 reader training records, stages, epochs, adapter mapping, checkpoint selection and exposure to development/evaluation sources. Its mean exceeds base Qwen3.5 while strict correctness remains lower.
9. **Prior art:** expand the current verified seed bibliography to recent visual-document agents, evidence-guided readers, refinement and efficient inference. Establish the exact difference from prior methods before asserting novelty.
10. **Release and formatting:** review model/data licenses; anonymize artifacts; check the actual venue/cycle's length and checklist requirements; run ACL formatting checks on the final PDF.

## Current evidence already included

- Full 2,271-question results for 12 base checkpoints and 5 systems, including completed direct textual RAG.
- Individual strict correctness, factuality and completeness, plus their displayed mean.
- Full cross-family failures rather than Qwen-only selection.
- Corrected Ministral fusion after Markdown parsing repair.
- Matched direct-reader fine-tuning comparison.
- A 200-question Gemma diagnostic and a negative 128-question training-source policy-selection pilot, both clearly labeled exploratory.

Do not claim that the title, present scores, or this draft guarantees an ACL main-conference acceptance or oral presentation.

## Frozen SCOPE-C extension (2026-11-01)

- Common FIT/CAL full-feedback policy-tree learning now replaces manual checkpoint-specific fallback choices. Qwen3 retains SCOPE because no new branch passes CAL; Qwen3.5/Gemma learn different branches. QA weights remain base; source verification is trained.
- Frozen historical full-suite Avg3 exceeds matched native VisDoM for all three checkpoints. Qwen3.5 still trails DR-V strict correctness; do not claim dominance on every metric.
- A new48-source transfer check and actual counterbalanced same-host execution controls are complete. Its small closed native retrieval pool/known chart images do not establish population non-inferiority.
- Initial20-question target cost panels are complete. A fixed independent80-question Gemma replication confirms20.06% mean GPU-work saving, with both host- and source-grouped intervals above zero. Policy unchanged; initial20 not pooled. Tail latency increases, so this is an average-cost result.
- Original vLLM main-table rows remain unchanged. New native-HF evidence belongs in its own appendix/report. Continuous-batch throughput, energy and provisioned node-hour savings remain unmeasured.


## Outline-led revision (2026-11-16)

- Primary table now uses the completed three-reader, six-system BGE@7 shared-pool comparison, with matching B331 visual controls. Historical twelve-reader, native-runtime, and tuning tables are separate.
- Added full individual primary metrics, mean time, retrieval sensitivity, eight-arm tuning repairs/harms, G² adaptation diagnostics, and two pipeline diagrams plus a quality/time plot.
- Corrected document counts to the actual 2–18 allowed-document pools, distinguished pages from documents, and used the exact semantic judge definitions.
- G² fidelity limitations remain unresolved; the manuscript does not attribute its quality gap to prompt sensitivity alone or use it for an unqualified primary superiority claim.
- Both positive modular-tuning evidence and negative preserving-composition evidence are retained. A consolidated legacy training source-exposure audit remains incomplete.
- Cost evidence now includes full-suite current means and separate native paired panels. Equal hardware work, tail-latency gains, energy, throughput, and equal-memory superiority remain unsupported.
- All prose remains in main.tex. The human-written outline is backed up intact. No raw experiment was modified and no new model evaluation was run.
