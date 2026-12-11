# Draft-Refine study preservation — 2026-12-11

Start with [recovery and reproduction instructions](docs/REPRODUCE.md) and the [verification report](docs/VERIFICATION.md).

- `snapshot/rag_baselines/`: readable source, manuscript, figure-generation code and compact experiment records.
- `artifacts/`: checksummed Git LFS archives of experiment inputs, answers, judgments, learned parameters, graph snapshots, source documents and referenced images.
- `manifests/`: exact inventory, per-file/per-part hashes and verification reports.
- `model-metadata/`, `environment/`: public dependency identities and recovery information.
- `tools/`: inventory, packing, credential scan, restoration and model recovery scripts.

This snapshot preserves the selected original results and later experimental variants separately. An incomplete timing rerun is retained as incomplete. See the verification report for the actual upload/restore checks performed.

## Quick links

- [Manuscript source](snapshot/rag_baselines/papers/draft_refine_acl_20261030/main.tex)
- [Selected comparison results](snapshot/rag_baselines/papers/draft_refine_acl_20261030/data/current_comparison.csv)
- [Answer-transition table](snapshot/rag_baselines/papers/draft_refine_acl_20261030/tables/answer_transitions.tex)
- [Method and training code](snapshot/rag_baselines/systems/)
- [Original frozen checker and route policies](snapshot/rag_baselines/experiments/b328_compiled_source_policy/frozen/)
- [Additional-model frozen configurations](snapshot/rag_baselines/experiments/b339_complete_model_suite/frozen/)
- [Figure generation and table-export code](snapshot/rag_baselines/papers/draft_refine_acl_20261030/scripts/)

Public base weights are recovered from pinned upstream revisions with verified SHA256 values. Learned study parameters are included in the LFS artifacts. Scratch purge does not affect the GitHub copy; the additional local archive lives under home rather than scratch.
