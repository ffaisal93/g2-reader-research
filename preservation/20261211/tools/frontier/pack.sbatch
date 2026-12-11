#!/bin/bash
#SBATCH -J rag-archive
#SBATCH -A lrn088
#SBATCH -p service
#SBATCH --qos=develop
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH -t 02:00:00
#SBATCH -o /ccs/home/faisalf/research_backups/draft-refine-20261211/pack.log
set -euo pipefail
cd /ccs/home/faisalf/research_backups/draft-refine-20261211/repository
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
$PY -u preservation/20261211/tools/capture_models.py > ../dependencies.log 2>&1 &
model_pid=$!
$PY -u preservation/20261211/tools/scan_secrets.py
$PY -u preservation/20261211/tools/pack_artifacts.py --workers 4
wait "$model_pid"
$PY - <<'PY'
from pathlib import Path
from email.parser import Parser
import json
root=Path('/lustre/orion/lrn088/scratch/faisalf/containers/scope_vllm_rocm_readonly_rootfs/opt/python/lib')
rows=[]
for p in root.glob('python*/site-packages/*.dist-info/METADATA'):
 msg=Parser().parsestr(p.read_text());rows.append(dict(name=msg['Name'],version=msg['Version']))
Path('preservation/20261211/environment/container-packages.json').write_text(json.dumps(sorted(rows,key=lambda x:x['name'].lower()),indent=2)+'\n')
print('Recorded container packages:',len(rows),flush=True)
PY
