# Complete matched answering-time panel — December 17

The panel is complete and audited: five models, nine methods and the same 64 questions, giving 320 question records and 2,880 timed method executions. All 45 original full-benchmark quality cells are unchanged.

- [Compact comparison PDF](previews/compact_comparison_preview.pdf)
- [Timing report](overlay/rag_baselines/experiments/b361_matched_all_method_timing/REPORT.md)
- [Final timing audit](overlay/rag_baselines/experiments/b361_matched_all_method_timing/FINAL_AUDIT.json)
- [Quality-preservation audit](overlay/rag_baselines/experiments/b361_matched_all_method_timing/QUALITY_PRESERVATION_AUDIT.json)
- [Main table source](overlay/rag_baselines/papers/draft_refine_acl_20261030/tables/current_comparison.tex)

Quality uses the selected original runs on all 2,271 questions. Each table cell now gives Avg3 above mean answering seconds in parentheses. All nine methods are measured fresh with explicit warmup and randomized method order. A question's nine measurements share one worker and warmup record. Initial retrieval, model and index loading are excluded for every method. Planning Graph creation, subsequent retrieval, source checking, generation and executed fallback work are included. These are warm answering-stage latencies, not end-to-end RAG time, GPU busy time or throughput. Offline graph construction and judging are excluded.

Adaptive-Refine reduces the matched mean answering time over fusion by 20.06–68.89% across the five models. G²-Reader takes 2.53–6.92 times as long as fusion. The raw data support these comparisons without replacing the original quality results.

## Recover or inspect the results

Install Git LFS, Python 3.10+ and zstd, then fetch this directory's LFS artifacts. The archive contains the raw question records, separate warmups, graph traces, logs, inputs, configuration metadata, source, tables and PDF previews. Every member and compressed part has a SHA256 manifest.

For an independent CPU-only audit of this update:

```sh
python preservation/20261217_matched_timing/tools/restore.py /path/to/recovery
python preservation/20261217_matched_timing/tools/replay_timing.py /path/to/recovery/rag_baselines
```

The replay tool reads only recovered files, rebases recorded warmup paths and verifies all 45 means, every warmup checksum, the common question set, unchanged quality fields and publication hashes. It needs neither GPUs nor the original absolute filesystem paths. `ARCHIVE_VERIFICATION.json` records the local restore and replay check; `REMOTE_LFS_VERIFICATION.json` records verification of a separately downloaded remote LFS object.

To recover the complete study for new GPU runs, first restore the [December 11 base archive](../20261211/docs/REPRODUCE.md), then restore this update into the same recovery directory and copy `overlay/rag_baselines/` over the recovered project. The overlay includes the actual offline cl100k_base and o200k_base tokenizer cache files. Model weights, learned checkers, route policies, frozen graphs, original labels and the container environment remain in the base archive or its pinned upstream model manifest. The December 11 tag is retained unchanged; its failed B361 status is historical and is superseded by this completed panel.

## Execution details

Small models use four workers per eight-GPU node, with one generation GPU and one native-checker GPU per worker. The 32B model uses two workers, each with two generation GPUs and two checker GPUs. The methods for a question always use the same worker. Warm and measured requests have distinct cache salts. No model was retrained and no new quality judging was performed.

Slurm supplied several shortened backfill allocations. Completed questions were retained; an interrupted question was remeasured with all nine methods on its new worker. The deadline guard was changed from a conservative warmup-based estimate to 180 seconds during recovery. This controls whether another question starts before the allocation ends; it does not change the timed algorithms, prompts or output limits. The source history and Slurm accounting retain that operational history. At peak, 21 GPU nodes were running, within the authorized 25-node limit.

`systems/b361_matched_all_method_timing/` contains the inference, graph timing, audit and scheduling entry points. `INPUTS.jsonl` has SHA256 `e31786778ab55b45242d8afbc9007d5ae4c70e34b213226f9306e1a8c48e44e8`. Use a separate output workspace for a new run; the recorded `STATE.json` is deliberately marked complete. Frontier scheduler and absolute-path/container bindings are documented in the base recovery guide. Exact wall times are not guaranteed on different hardware.

The compact and Results previews compile successfully. As documented in the base archive, the full manuscript still references the unavailable `figures/visual-rag.drawio.png`; this update does not substitute a different full-paper PDF.
