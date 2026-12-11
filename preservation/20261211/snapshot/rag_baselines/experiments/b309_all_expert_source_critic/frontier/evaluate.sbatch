#!/bin/bash
#SBATCH -J four-expert-readout-states
#SBATCH -p batch
#SBATCH -A lrn088
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH -t 00:08:00
#SBATCH -o /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b309_all_expert_source_critic/logs/evaluate-%A_%a.out
#SBATCH -e /lustre/orion/lrn088/scratch/faisalf/rag_baselines/experiments/b309_all_expert_source_critic/logs/evaluate-%A_%a.err
set -euo pipefail
ROOT=/lustre/orion/lrn088/scratch/faisalf
export PROJECT=$ROOT/rag_baselines
export RUNTIME=/tmp/b309_source_$SLURM_JOB_ID
mkdir -p "$RUNTIME"/{hf,xdg,tmp,triton,torch}
export HF_HOME=$RUNTIME/hf XDG_CACHE_HOME=$RUNTIME/xdg TMPDIR=$RUNTIME/tmp TRITON_CACHE_DIR=$RUNTIME/triton TORCH_HOME=$RUNTIME/torch PYTHONPATH=$PROJECT PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
families=(q3 q35 gemma4_e4b)
export FAMILY=${families[$((SLURM_ARRAY_TASK_ID/4))]}
export EVAL_NODE_SHARD=$((SLURM_ARRAY_TASK_ID%4))
cleanup(){ rc=$?; /lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -m systems.b309_all_expert_source_critic.workflow --exit-code "$rc"; case "$RUNTIME" in /tmp/b309_source_*) rm -rf -- "$RUNTIME";; esac; }; trap cleanup EXIT
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((20000+SLURM_JOB_ID%20000)) NCCL_SOCKET_IFNAME=lo
case "$FAMILY" in
 q3) MODEL=Qwen-Qwen3-VL-2B-Instruct;;
 q35) MODEL=Qwen-Qwen3.5-2B;;
 gemma4_e4b) MODEL=google-gemma-4-E4B-it;;
 *) exit 2;;
esac
cp -a "$ROOT/models/$MODEL" "$RUNTIME/model"
cd "$PROJECT"
srun --kill-on-bad-exit=1 --ntasks=8 --gpus-per-task=1 --cpus-per-task=7 --gpu-bind=closest bash "$PROJECT/experiments/b309_all_expert_source_critic/frontier/evaluate_worker.sh"
