# Draft-Refine study preservation — 2026-12-11

Start with [recovery and reproduction instructions](docs/REPRODUCE.md).

- `snapshot/rag_baselines/`: readable source, manuscript, figure-generation code and compact experiment records.
- `artifacts/`: checksummed Git LFS archives of experiment inputs, answers, judgments, learned parameters, graph snapshots, source documents and referenced images.
- `manifests/`: exact inventory, per-file/per-part hashes and verification reports.
- `model-metadata/`, `environment/`: public dependency identities and recovery information.
- `tools/`: inventory, packing, credential scan, restoration and model recovery scripts.

This snapshot preserves the selected original results and later experimental variants separately. An incomplete timing rerun is retained as incomplete. See the verification report for the actual upload/restore checks performed.
