#!/bin/bash
#SBATCH -J b89-router-refit
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:05:00
#SBATCH --exclude=frontier09217,frontier02998,frontier03728,frontier09221
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b89_outcome_router/logs/router_refit_%j.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b89_outcome_router/logs/router_refit_%j.err
set -euo pipefail
SCRATCH=/lustre/orion/lrn088/scratch/faisalf
PROJECT=$SCRATCH/rag_baselines
EXP=$PROJECT/experiments/b89_outcome_router
PY=$SCRATCH/multilingual_uncertainty/.venv/bin/python
RUNTIME=/tmp/b89_router_refit_${SLURM_JOB_ID}
mkdir -p "$RUNTIME"/{home,hf,xdg,tmp} "$EXP/results" "$EXP/logs"
export HOME=$RUNTIME/home HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp PYTHONPATH=$PROJECT

"$PY" "$PROJECT/systems/b89_outcome_router/train_router.py" \
  --seed "$EXP/data/seed285_clean.jsonl" --synthetic "$EXP/data/synthetic_validated.jsonl" \
  --embedding "$EXP/embeddings/all_questions.npz" \
  --taxonomy-models "$PROJECT/experiments/b88_taxonomy_router/results/qwen3/models" \
  --eval-data "$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/data/complete1514/diagnostic.jsonl" \
  --qwen3-pairs "$EXP/judgments/qwen3/records" --qwen3-pairs "$EXP/judgments_synthetic/qwen3/records" \
  --qwen3-eval-b47 "$PROJECT/eval_packets/b40_b47_b79_b80_frontier_eval_20261020/evaluation/semantic/records" --qwen3-eval-b47-arm b47 \
  --qwen3-eval-b82 "$PROJECT/experiments/b82_modular_agent/evaluation/complete1514_semantic/records" --qwen3-eval-b82-arm b82 \
  --qwen3-eval-records "$PROJECT/experiments/b82_modular_agent/evaluation/complete1514_selected/records" \
  --qwen35-pairs "$EXP/judgments/qwen35/records" --qwen35-pairs "$EXP/judgments_synthetic/qwen35/records" \
  --qwen35-eval-b47 "$PROJECT/training_packets/qwen35_b40_b47_optimized_20261022/evaluation/full1514_semantic/records" --qwen35-eval-b47-arm q35_best \
  --qwen35-eval-b82 "$PROJECT/experiments/b85_b82_qwen3_qwen35_comparison/evaluation/trained_qwen35_b82/judgments" --qwen35-eval-b82-arm trained_qwen35_b82 \
  --qwen35-eval-records "$PROJECT/experiments/b83_qwen35_2b_live_router/evaluation/complete1514/lr5e5/b82/records" \
  --output "$EXP/results"
echo "B89 router refit and full frozen evaluation PASS"
