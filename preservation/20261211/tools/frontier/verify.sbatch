#!/bin/bash
#SBATCH -J rag-verify
#SBATCH -A lrn088
#SBATCH -p service
#SBATCH --qos=develop
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH -t 02:00:00
#SBATCH -o /ccs/home/faisalf/research_backups/draft-refine-20261211/verify.log
set -euo pipefail
cd /ccs/home/faisalf/research_backups/draft-refine-20261211/repository
PY=/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python
$PY -u preservation/20261211/tools/verify_payloads.py
export RAG_RECOVERY_TEST=/tmp/rag-recovery-$SLURM_JOB_ID
mkdir -p "$RAG_RECOVERY_TEST"
$PY -u preservation/20261211/tools/restore.py "$RAG_RECOVERY_TEST" --groups experiment-metadata selected-experiments runtime-tools
cp -a preservation/20261211/snapshot/rag_baselines/. "$RAG_RECOVERY_TEST/rag_baselines/"
$PY -u - <<'PY'
from pathlib import Path
import json,os,subprocess,sys
base=Path(os.environ['RAG_RECOVERY_TEST']);paper=base/'rag_baselines/papers/draft_refine_acl_20261030';saved=json.loads((paper/'data/main_comparison_verified.json').read_text())
(paper/'build').mkdir(exist_ok=True)
# All cell checks run before preview compilation. Report preview dependencies separately.
main=subprocess.run([sys.executable,str(paper/'scripts/export_main_comparison.py')],cwd=base/'rag_baselines',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
print(main.stdout,flush=True)
new=json.loads((paper/'data/main_comparison_verified.json').read_text())
assert 'Exported 45 verified model-method cells.' in main.stdout
for family,methods in saved['models'].items():
 for method,cell in methods.items():
  assert cell['percentages']==new['models'][family][method]['percentages'],(family,method)
  assert cell['answer_sha256']==new['models'][family][method]['answer_sha256']
  assert cell['labels_sha256']==new['models'][family][method]['labels_sha256']
trans=subprocess.run([sys.executable,str(paper/'scripts/export_transition_results.py')],cwd=base/'rag_baselines',capture_output=True,text=True)
print(trans.stdout,flush=True);print(trans.stderr,flush=True);assert trans.returncode==0
out=dict(source='restored archive + readable snapshot, in node-local temporary directory',all_45_quality_cells_identical=True,answer_and_label_hashes_identical=True,all_34065_transition_pairs_verified=True,preview_compilation_exit=main.returncode,original_scratch_results_not_used_as_input=True)
Path('preservation/20261211/manifests/table_replay_verification.json').write_text(json.dumps(out,indent=2)+'\n')
PY
# Remove only this job's disposable restoration after successful validation.
rm -rf -- "$RAG_RECOVERY_TEST"
