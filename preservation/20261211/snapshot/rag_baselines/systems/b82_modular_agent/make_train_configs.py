#!/usr/bin/env python3
"""Write reproducible LLaMA-Factory configs for independent B82 adapters."""

from pathlib import Path


ROOT = Path("/lustre/orion/lrn088/scratch/faisalf/rag_baselines")
SYSTEM = ROOT / "systems/b82_modular_agent"
EXPERIMENT = ROOT / "experiments/b82_modular_agent"
BASE = ROOT / "eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47"

for task in ("search", "locate", "ask", "ground", "solve"):
    steps = 150 if task == "ground" else 75
    text = f"""### model
model_name_or_path: {BASE}
image_max_pixels: 1003520
video_max_pixels: 16384
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target: q_proj,k_proj,v_proj,o_proj
freeze_vision_tower: true
freeze_multi_modal_projector: true

### data
dataset_dir: {EXPERIMENT}/data/llamafactory
dataset: b82_{task}_train
template: qwen3_vl_nothink
cutoff_len: 8192
max_samples: {600 if task == 'ground' else 300}
preprocessing_num_workers: 8
dataloader_num_workers: 0
overwrite_cache: true
data_shared_file_system: true

### output
output_dir: {EXPERIMENT}/adapters/{task}
logging_steps: 1
save_strategy: steps
save_steps: {30 if task == 'ground' else 15}
save_total_limit: 2
plot_loss: true
overwrite_output_dir: true
report_to: none

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 1
learning_rate: 5.0e-5
max_steps: {steps}
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
gradient_checkpointing: true
ddp_timeout: 180000000
do_eval: false
"""
    (SYSTEM / f"{task}_lf.yaml").write_text(text)

