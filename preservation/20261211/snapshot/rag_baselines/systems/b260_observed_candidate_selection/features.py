"""Compare observed candidates, rather than forecasting an unseen answer."""
import argparse,hashlib,json,time
import numpy as np
from systems.b259_post_ground_value.features import observations,summarize,ROOT,SOURCE,BANK
from systems.b256_graph_evidence_probe.run import GraphChecker
from systems.b156_native_source_clean_policy.native import read,atomic
HERE=ROOT/'experiments/b260_observed_candidate_selection'

def measure(checker,row,state):
 tick=time.perf_counter();draft=state['joint_answer'];final=state['reference_answer']
 value=observations(checker,row,draft,final,state['stages']['solve'])
 support=checker.feature(row,draft)
 # Both candidates' support is observed. Agreement alone does not establish truth.
 relative=np.asarray(value['evidence'][:13])-summarize(support)
 value['evidence']+=summarize(support).tolist()+relative.tolist()
 value['gpu_seconds']+=support['gpu_seconds'];value['wall_seconds']=time.perf_counter()-tick
 value['pair_count']+=support['pair_count'];value.pop('ground_note',None)
 value.pop('no_future_solver_answer_in_features',None)
 value['solver_answer_observed_before_selection']=True
 value['both_candidates_already_computed']=True
 value['can_skip_solver']=False
 return value

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--family',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();checker=GraphChecker(a.model)
 rows=[(s,r) for s in ['fit','calibration'] for r in read(SOURCE/'splits'/s/'generation.jsonl')]
 for i,(split,row) in enumerate(rows):
  if i%a.num_shards!=a.shard_index:continue
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'features'/split/a.family/name
  if dest.exists():continue
  state=json.loads((BANK/'states'/split/a.family/name).read_text())
  value=measure(checker,row,state);atomic(dest,dict(id=row['id'],family=a.family,split=split,measurement=value))
  print(json.dumps(dict(id=row['id'],split=split,gpu_seconds=value['gpu_seconds'])),flush=True)
if __name__=='__main__':main()
