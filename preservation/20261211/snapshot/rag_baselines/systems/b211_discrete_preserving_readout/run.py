"""Public instruction prior chooses an existing answer; no new answer prose."""
import argparse,hashlib,json,os,time
import numpy as np
import torch
from systems.b200_instruct_comparison.data import SYSTEM,user
from systems.b209_calibrated_page_budget.run import ROOT,SOURCE,HERE as BUDGET
from systems.b156_native_source_clean_policy.native import read,atomic
HERE=ROOT/'experiments/b211_discrete_preserving_readout'
def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1);processor=reader.processor;model=reader.model;tokenids=[processor.tokenizer.encode(v,add_special_tokens=False) for v in ['A','B']];assert all(len(v)==1 for v in tokenids);tokenids=[v[0] for v in tokenids]
 source={r['id']:r for r in read(SOURCE/'splits/calibration/generation.jsonl')}
 for path in sorted((BUDGET/'records'/a.family).glob('*.json'))[a.shard_index::a.num_shards]:
  dest=HERE/'records'/a.family/path.name
  if dest.exists():continue
  r=json.loads(path.read_text());joint=r['joint_answer'];full=r['arms']['selected']['answer'].strip() or joint;same=joint.strip()==full.strip();scores=[];gpu=0.;wall=0.
  for rev in [False,True]:
   if same:scores.append(0.);continue
   tick=time.perf_counter();messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user(source[r['id']],joint,full,rev))];prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False);x=processor(text=[prompt],return_tensors='pt',truncation=True,max_length=4096).to('cuda');start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);torch.cuda.synchronize();start.record()
   with torch.inference_mode():logits=model(**x,use_cache=False,logits_to_keep=1).logits[0,-1,tokenids].float()
   end.record();torch.cuda.synchronize();gpu+=start.elapsed_time(end)/1000;wall+=time.perf_counter()-tick;delta=float(logits[1]-logits[0]);scores.append(-delta if rev else delta)
  choose=bool(np.mean(scores)>0 and not same);atomic(dest,dict(id=r['id'],family=a.family,choose_refinement=choose,score=float(np.mean(scores)),answer=full if choose else joint,identical_guard=same,prefill_gpu_seconds=gpu,prefill_response_seconds=wall,public_base_no_adapter=True,online_teacher=False,calibration_only=True,cold_stage_cost_not_pipeline_cost=True,comparison_model_forwards=0 if same else 2))
 print(json.dumps(dict(family=a.family,shard=a.shard_index,finished=True)),flush=True)
if __name__=='__main__':main()
