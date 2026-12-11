"""Independent one-GPU workers; calibration spread across many short nodes."""
import argparse,hashlib,time
from pathlib import Path
from peft import PeftModel
from systems.b268_dual_verified_cached_solver.data import HERE,ROOT
from systems.b267_cached_adaptive_solver.core import potential_edit
from systems.b262_cached_visual_selector.smoke import capture
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
 from systems.b138_state_aware_cascade.runner import Reader
 from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
 from systems.b139_shared_prefix_controller.run import context,answer
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=64);a=p.parse_args();reader=Reader(a.family,a.model);model=PeftModel.from_pretrained(reader.model,str(HERE/'training'/a.family/'adapter'),is_trainable=False);model.eval()
 for r in [r for r in read(HERE/'data'/(a.family+'.jsonl')) if r['split']=='calibration'][a.shard_index::a.num_shards]:
  paths={mode:HERE/'calibration'/a.family/mode/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json') for mode in ['public','trained']}
  if all(p.exists() for p in paths.values()):continue
  user='Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks'])
  with model.disable_adapter():value,state=capture(reader,VISUAL_PRIORITY,user,r['candidate_pages'])
  assert value['answer']==r['draft'],('Frozen root changed',r['id'])
  for mode,path in paths.items():
   if path.exists():continue
   tick=time.perf_counter()
   if mode=='public':
    with model.disable_adapter():result=potential_edit(reader,state,r['question'],r['ground'],cap=512)
   else:result=potential_edit(reader,state,r['question'],r['ground'],cap=512)
   parsed=answer(result['edit_answer']);result.update(id=r['id'],family=a.family,mode=mode,raw_edit_answer=result['edit_answer'],edit_answer=parsed or r['draft'],empty_edit_falls_back_to_draft=not bool(parsed),query_copy_and_edit_wall_seconds=time.perf_counter()-tick,base_draft_exact=True,prefix_generation=value,not_full_serving_measurement=True);atomic(path,result);print(str(dict(id=r['id'],family=a.family,mode=mode,complete=True)),flush=True)
  del state
if __name__=='__main__':main()
