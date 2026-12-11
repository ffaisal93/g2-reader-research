# Recover and reproduce the December 11 study snapshot

This archive preserves the original Check-and-Refine and Adaptive-Refine runs selected for the manuscript. Later candidate/checker variants are retained as separate experiments, not substituted into the main comparison. The snapshot is evidence of the files that existed on this date, not a claim that all experiments succeeded.

## 1. Download and restore

Install Git LFS, Python 3.10+ and `zstd`. For a fresh clone, use `GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch archive/draft-refine-20261211 git@github.com:ffaisal93/g2-reader-research.git`. Inside it, set `git config lfs.storage /large-volume/draft-refine-lfs` before `git lfs pull` if home has a quota. Keep the LFS cache and restored workspace on a volume with enough room: the restored study is about 33 GiB, in addition to archive files and any downloaded public models. The numbered `.part` files are consecutive portions of one zstd stream per group; they are not independent archives. LFS pointers alone are not a backup of the data.

From the repository root:

```sh
python preservation/20261211/tools/restore.py /path/to/recovery
cp -a preservation/20261211/snapshot/rag_baselines/. /path/to/recovery/rag_baselines/
```

The restore script checks the SHA256 and size of every archive part, rejects absolute/traversal paths and checks each extracted file against its manifest. Copying the readable snapshot last preserves the exact manuscript/code captured here. Use `--verify-only` to check archive parts without extraction or `--groups GROUP` to restore selected groups.

Every `manifests/<group>.json` lists the original relative paths, sizes and hashes. `inventory.json` records the selected file closure and missing-path diagnostics. Archive groups are deduplicated by original relative path. Identical small-file content within a group is stored once with safe archive hardlinks; restoration recreates every original path. Public base-model weight files and the 22 GB container are recovered separately, not duplicated in LFS.

## 2. Reproduce published tables without GPUs

The paper is `rag_baselines/papers/draft_refine_acl_20261030`. Its `data/` contains the verified comparison ledger, per-question transition records, original judge labels and provenance hashes. These support table checks without regenerating answers.

From the recovered `rag_baselines` root:

```sh
python papers/draft_refine_acl_20261030/scripts/export_main_comparison.py
python papers/draft_refine_acl_20261030/scripts/export_transition_results.py
```

The first exporter verifies all 45 model-method cells against the selected per-question answers and labels, then invokes the timing refresh. The latter may compile standalone previews using the Tectonic 0.17.0 binary restored by the `runtime-tools` archive. The `tex-cache` archive also restores the TeX bundle files used by the previews, so their build does not depend on a fresh download. Generated tables and existing review PDFs are preserved as well. The transition exporter checks 34,065 before/after pairs against final main-table scores. Run these commands in a disposable restored copy because exporters rewrite generated tables/ledgers.

The main full-paper build currently lacks `figures/visual-rag.drawio.png`. This archive retains that state and existing standalone review PDFs; it does not silently invent a replacement figure.

## 3. Restore models and the GPU environment

`manifests/public_models.json` records model repository IDs, cached revisions when available, exact SHA256 values and sizes. Tokenizers/configuration are also saved under `model-metadata/`. `tools/download_models.py DESTINATION` retrieves pinned files and verifies their hashes. Some models require acceptance of their upstream license and a locally configured Hugging Face credential. No credential is distributed here. If a file has no cached revision, the script deliberately stops rather than silently use a new revision.

The upstream container identity, immutable digest, package list and original definition are under `environment/`. Recover that digest with Apptainer and restore the dependency overlays from the archives. Public base models are upstream dependencies, not newly trained artifacts. The study's learned LoRA adapters, quality/ranking heads, policies and checkpoint interpolation information are archived.

Original jobs use absolute Frontier paths and frozen configuration hashes. To run unmodified jobs, mount the recovered workspace at `/lustre/orion/lrn088/scratch/faisalf` inside the container, with sibling `rag_baselines`, `models`, `containers` and `tools` directories. Do not blindly rewrite frozen JSON paths or hashes. On another cluster, change only the scheduler/container wrapper in a new working copy and document that change. Original hardware was AMD MI250X on Frontier; exact wall time and bitwise regenerated model outputs are not guaranteed on different hardware or libraries.

## 4. Main experiment map

| Record | Purpose |
|---|---|
| `experiments/b331_matched_baselines` | Matched generation baselines before question-pool/BGE correction |
| `experiments/b332_question_pool` | Question-specific allowed pools and corrected BM25 |
| `experiments/b334_bge7` | BGE top-7 matched results and original compiled policies |
| `experiments/b336_qwen35_4b_baselines` | Additional 4B baseline cells |
| `experiments/b339_complete_model_suite` | Five-model completion, checker training/calibration, manifest linking earlier selected cells |
| `experiments/b355_joint_draft_baseline` | Five-model joint text+image single-call baseline |
| `experiments/b340_global_content_graph` | Qwen3-VL-32B global graph and answers |
| `experiments/b341_global_qwen3_2b` | Qwen3-VL-2B global graph and answers |
| `experiments/b342_global_qwen35_2b` | Qwen3.5-2B global graph and answers |
| `experiments/b343_global_gemma4_e4b` | Gemma-4-E4B global graph and answers |
| `experiments/b358_global_qwen35_4b` | Qwen3.5-4B global graph and answers |
| `experiments/b346_matched_warm_timing` | Historical matched 64-question non-graph warm timing panel |
| `experiments/b360_answer_transition_audit` | Extra judge labels for paired candidate transitions |
| `experiments/b361_matched_all_method_timing` | Incomplete/failed attempt to match all-method timing; not a completed measurement |

Use `papers/.../data/main_comparison_verified.json`, its source/hash ledger and `b339.../MANIFEST.json` to resolve the exact source of every selected cell. Historical full-run graph times and 64-question warm times have different scopes; they must not be divided to claim a matched speedup.

## 5. Training, inference and ingestion entry points

All original `systems/` modules, `common/` helpers, experiment `frontier/` job files and vendored implementations are in the readable snapshot. In each system, inspect `common.py` and the job scripts before executing; some workflow modules submit real Slurm jobs.

- Original checker supervision/adapters: `systems/b309_all_expert_source_critic/{data,train,features}.py`; role-quality and difference-ranker work: `b311_all_expert_role_readouts`, `b312_all_expert_difference_ranker`; frozen deployment and five-model completion: `systems/b339_complete_model_suite/`.
- Original answer-route fitting/calibration: `systems/b328_compiled_source_policy/policy.py`; larger-model fitting and deployment: `systems/b339_complete_model_suite/{postfit,run,critic,features}.py`. Frozen JSON files specify exact checkpoint paths, feature settings, thresholds and policies.
- Main generation baselines: `systems/b331_matched_baselines/`, BGE retrieval `systems/b334_bge7/`, and larger-model suite above. Joint answering: `systems/b355_joint_draft_baseline/`.
- Global graph ingestion/evolution/online filtering: `systems/b340_global_content_graph/` and the corresponding model-specific global modules. Final graph `graph/3` arrays and nodes are archived for all five models. Raw PDFs, parser JSON and referenced visual assets allow ingestion recovery. Online similarity retrieval and neighbor expansion remain restricted to each question's allowed document IDs.
- Direct-reader fine-tuning: `training_packets/qwen35_b40_b47_replication_20261022/{scripts,data,assets,provenance,slurm}` and the optimized packet. Scripts include data construction, LoRA training, merge and interpolation. The deployed Qwen3 B47 checkpoint uses the saved B40/B47 interpolation manifest; merely loading B47's adapter does not reconstruct that checkpoint.
- Figures: `papers/.../scripts/draw_*method_diagrams.py`, `draw_experiment_diagrams.py` and the saved figure files. `package_overleaf.py` is preserved with the manuscript.

The benchmark has 2,271 questions. Current text retrieval is BGE-base-en-v1.5 top 7 and image retrieval is ColQwen2 top 5 within the same question-specific pool. Frozen inputs preserve exact retrieved evidence. Teacher reference/source-conditioned labels and final reference-conditioned evaluation labels are different records; neither is an online feature. Retained empty answers remain failures in final evaluation.

## 6. Deliberate exclusions

Two unused upstream Transformers CI test utility files containing sandbox CI tokens are omitted; their paths and original hashes are recorded in `excluded_test_fixtures.json`. Transient job caches, duplicate intermediate graph snapshots, Python bytecode, the 18 GB `core` crash dump, credentials, complete public base weights and the container binary are excluded. This is a curated study archive rather than a byte-for-byte mirror of scratch. `inventory.json`, per-file hashes, public-model fingerprints and container identity state exactly what was preserved. Missing historical files cannot be recreated by this snapshot; any discovered gap is recorded rather than represented as complete.
