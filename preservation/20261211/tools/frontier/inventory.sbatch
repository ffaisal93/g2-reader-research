#!/bin/bash
#SBATCH -J rag-preserve
#SBATCH -A lrn088
#SBATCH -p service
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH -t 02:00:00
#SBATCH -o /ccs/home/faisalf/research_backups/draft-refine-20261211/inventory.log
set -euo pipefail
cd /ccs/home/faisalf/research_backups/draft-refine-20261211/repository
/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python -u preservation/20261211/tools/build_inventory.py
