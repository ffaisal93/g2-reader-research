import hashlib,json,os,shutil,time
from pathlib import Path
from systems.b219_matched_pair_selector.data import ROOT,HERE,BANK,main as prepare
from systems.b156_native_source_clean_policy.native import atomic
from systems.b159_native_refinement_value.workflow import submit

def main():
 while not (BANK/'READY.json').exists():time.sleep(25)
 prepare();reuse={}
 for variant in ['uniform','balanced']:
  a=HERE/'data'/('q35_'+variant+'.jsonl');b=ROOT/'experiments/b215_balanced_pair_selector/data'/a.name;assert a.read_bytes()==b.read_bytes(),'Q35 data differ; do not reuse checkpoints.'
  src=ROOT/'experiments/b215_balanced_pair_selector/adapters/q35'/variant;dest=HERE/'adapters/q35'/variant;assert (src/'TRAINING_COMPLETE.json').exists();dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():shutil.copytree(src,dest,copy_function=os.link)
  for p in (ROOT/'experiments/b215_balanced_pair_selector/calibration/q35'/variant/'full').glob('*.json'):
   target=HERE/'calibration/q35'/variant/p.name;target.parent.mkdir(parents=True,exist_ok=True)
   if not target.exists():os.link(p,target)
  reuse[variant]=dict(training_data_sha256=hashlib.sha256(a.read_bytes()).hexdigest(),training_recipe_identical=(ROOT/'systems/b215_balanced_pair_selector/train.py').read_bytes()==(ROOT/'systems/b219_matched_pair_selector/train.py').read_bytes(),checkpoint_source=str(src),same_one_epoch_checkpoint_reused_without_further_updates=True,calibration_inputs_identical_to_original_full_pool=True)
 atomic(HERE/'Q35_REUSE_AUDIT.json',reuse)
 job=None
 while job is None:
  job=submit(str(HERE/'frontier/train.sbatch'),[0,1])
  if job is None:time.sleep(25)
 atomic(HERE/'JOB.json',dict(job=job))
if __name__=='__main__':main()
