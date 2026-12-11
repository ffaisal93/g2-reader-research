"""Fit cheap CPU readouts only once complete FIT annotations are attempted."""
import fcntl,hashlib,json,os,tempfile
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b297_expert_readout_repair';ACTUAL=ROOT/'experiments/b296_actual_expert_training'
def read(p):
 with p.open() as f:return [json.loads(l) for l in f if l.strip()]
def main():
 with (HERE/'READOUT_WORKFLOW.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);blocked=set(json.loads((ACTUAL/'teacher/WITHHELD_QUESTIONS.json').read_text())['ids']);sm=json.loads((ACTUAL/'teacher/SOURCE_MAP.json').read_text());pm=json.loads((ACTUAL/'teacher/PRIMARY_MAP.json').read_text());states={};ready=[]
  for family in ['q3','q35','gemma4_e4b']:
   if (HERE/'training'/family/'COMPLETE.json').exists():states[family]=dict(phase='complete');continue
   missing=set()
   for row in read(HERE/'inputs'/(family+'.jsonl')):
    if row['split']!='fit' or row['id'] in blocked:continue
    uid=sm[family+'::'+row['id']]['uid']
    if not (ACTUAL/'teacher/source'/(uid+'.json')).exists():missing.add('source:'+uid)
    for arm in ['joint','text','refined','fusion']:
     uid=pm[family+'::'+arm+'::'+row['id']]
     if not (ACTUAL/'teacher/primary'/(uid+'.json')).exists():missing.add('primary:'+uid)
   states[family]=dict(phase='ready' if not missing else 'waiting_complete_annotations',missing_unique=len(missing))
   if not missing:ready.append(family)
  (HERE/'READOUT_STATE.json').write_text(json.dumps(states,indent=2));print(json.dumps(states),flush=True)
  if ready:
   with tempfile.TemporaryDirectory(prefix='b297_readout_') as cache:
    for name in ['HF_HOME','XDG_CACHE_HOME','TRITON_CACHE_DIR','TORCH_HOME']:
     path=Path(cache)/name;path.mkdir();os.environ[name]=str(path)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1'
    from systems.b297_expert_readout_repair.train import main as fit
    from systems.b297_expert_readout_repair.diagnose import main as diagnose
    for family in ready:
     fit(family);diagnose(family);states[family]=dict(phase='complete');(HERE/'READOUT_STATE.json').write_text(json.dumps(states,indent=2))
if __name__=='__main__':main()
