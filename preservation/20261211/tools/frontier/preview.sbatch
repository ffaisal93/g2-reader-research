#!/bin/bash
#SBATCH -J rag-pdf-check
#SBATCH -A lrn088
#SBATCH -p service
#SBATCH --qos=develop
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH -t 00:20:00
#SBATCH -o /ccs/home/faisalf/research_backups/draft-refine-20261211/preview.log
set -euo pipefail
cd /ccs/home/faisalf/research_backups/draft-refine-20261211/repository
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
export RAG_PREVIEW_TEST=/tmp/rag-preview-$SLURM_JOB_ID
$PY preservation/20261211/tools/restore.py "$RAG_PREVIEW_TEST" --groups runtime-tools tex-cache
mkdir -p "$RAG_PREVIEW_TEST/rag_baselines/papers"
cp -a preservation/20261211/snapshot/rag_baselines/papers/draft_refine_acl_20261030 "$RAG_PREVIEW_TEST/rag_baselines/papers/"
$PY - <<'PY'
from pathlib import Path
import os,subprocess,json
base=Path(os.environ['RAG_PREVIEW_TEST']);paper=base/'rag_baselines/papers/draft_refine_acl_20261030';env=os.environ.copy();env.update(XDG_CACHE_HOME=str(base/'cache'),TECTONIC_CACHE_DIR=str(base/'cache/tectonic'))
result={}
for name in ['results_and_ablations_review','results_review']:
 p=subprocess.run([str(base/'tools/tectonic-0.17.0/tectonic'),'--keep-logs','--outdir','build',name+'.tex'],cwd=paper,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
 result[name]=dict(exit_code=p.returncode,log=p.stdout,pdf_exists=(paper/'build'/(name+'.pdf')).exists());print(name,p.returncode,p.stdout[-3000:],flush=True)
Path('preservation/20261211/manifests/preview_replay_verification.json').write_text(json.dumps(result,indent=2)+'\n')
PY
rm -rf -- "$RAG_PREVIEW_TEST"
