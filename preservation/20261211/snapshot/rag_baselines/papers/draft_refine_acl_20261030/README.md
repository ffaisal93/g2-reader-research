# Draft-Refine working manuscript

Edit **main.tex**. All manuscript prose, including appendices, is in that file. The earlier `sections/` files are retained as historical reference and are not included in the build. The user's original introductory outline and previous manuscript are preserved in `backups/outline_revision_20261116_162155/`.

The current structure follows the outline: introduction and four research questions; task and benchmark dataset; cited background and related work; evaluation data and metrics; training/calibration data; four experiments; implementation; findings by question; discussion; conclusion; limitations; supporting appendices.

## Build and upload

On Frontier, run `make pdf`. The build writes `build/main.pdf`, then publishes regular copies to `main.pdf` and `main_latest.pdf` so PDF viewers can detect the updated files. Run `make zip` to refresh `draft_refine_acl_overleaf.zip`. Upload that ZIP as a new Overleaf project, choose `main.tex`, and use pdfLaTeX with BibTeX. No local scratch paths are required by the portable LaTeX project.

## Evidence and figures

- `tables/current_comparison.tex` and `data/current_comparison.csv`: current BGE@7 six-system comparison for three readers, using B331 visual-only controls.
- `tables/g2_adaptation.tex` and `g2_diagnostics.tex`: constrained G²-Reader adaptation, explicitly separate from the primary method ranking.
- `tables/tuning_components.tex`: eight historical controlled draft/later-role combinations with repairs and harms.
- `tables/fine_tuning.tex`: historical one-call base/tuned comparisons, all three metrics retained.
- `tables/retriever_sensitivity.tex`: question-pool BM25@5 versus BGE@7.
- `tables/main_results.tex` and the historical appendix tables: older twelve-reader results; they are not the current primary protocol.
- `figures/architecture.tex`: current Draft-Refine dependencies.
- `figures/scope_overview.tex`: SCOPE-C inference and offline learning.
- `figures/current_quality_latency.pdf`: static plot of the primary table, generated with Matplotlib.
- `data/study_evidence.json`: machine-readable evidence, training-source counts, and pool statistics.
- `data/STUDY_SOURCE_MANIFEST.json`: SHA-256 provenance for the revised evidence exports. The older `SOURCE_MANIFEST.json` applies to the historical result export.
- `data/prompts_tex.tex` and `references.bib`: instruction snapshots and bibliography.

`make tables` regenerates historical tables first, then the current and supporting evidence tables. `scripts/export_study_evidence.py` reads frozen project reports and does not run model inference. `make figures` uses the scratch Python environment with Matplotlib; override `PLOT_PYTHON` when needed. Tables and figures must both be regenerated if their source reports deliberately change.

## Interpretation

The main evaluation is historically inspected, not an untouched test. G²-Reader measurements are legitimate records of the executed constrained adaptation, but context/retrieval/planning differences prevent a faithful reproduction or unqualified method-superiority claim. SCOPE-C has a trained critic and extra resident model; baseline timing boundaries and hardware work are not all identical. Historical tuning results support role/composition dependence, not a general claim that tuning cannot help planning.

Raw model outputs, policies, and experiment scores are unchanged by this revision. No new GPU evaluation was launched for manuscript preparation. The complete manuscript is a working draft; venue length reduction, independent evaluation, source-exposure auditing, and human grading validation remain separate work.
