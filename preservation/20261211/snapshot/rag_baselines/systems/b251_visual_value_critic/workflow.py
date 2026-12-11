"""Finish fixed one-epoch runs using bounded checkpointed allocations."""
import json,runpy,time,subprocess
from systems.b251_visual_value_critic.data import HERE
from systems.b156_native_source_clean_policy.native import atomic
from systems.b159_native_refinement_value.workflow import queue,submit

def done(task):
 family=['q3','q35'][task//2];kind=['value','adequacy'][task%2]
 return (HERE/'training'/family/kind/'TRAINING_COMPLETE.json').exists() and all(len(list((HERE/'calibration'/family/kind/mode).glob('*.json')))==128 for mode in ['public','trained'])

def main():
 path=HERE/'RESUME_STATE.json';state=json.loads(path.read_text()) if path.exists() else dict(jobs=[],phase='fixed_one_epoch_resumable')
 while not all(done(t) for t in range(4)):
  q={r[0] for r in queue()};missing=[]
  for task in range(4):
   if done(task) or any(j+'_'+str(task) in q for j in state['jobs']):continue
   for j in state['jobs']:
    s=subprocess.check_output(['sacct','-n','-X','-j',j+'_'+str(task),'--format=State','--parsable2'],text=True)
    assert not any(x in s for x in ['FAILED','OUT_OF_MEMORY']),dict(job=j,task=task,states=s)
   missing.append(task)
  if missing:
   j=submit(str(HERE/'frontier/train.sbatch'),missing)
   if j:state['jobs'].append(j)
  atomic(path,state);time.sleep(20)
 runpy.run_module('systems.b251_visual_value_critic.report',run_name='__main__');state['phase']='calibration_screen_complete_no_confirmation_claim';atomic(path,state)
if __name__=='__main__':main()
