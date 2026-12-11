"""Same public-base, order-symmetric candidate arbitration for either backbone."""
import argparse,hashlib,json,time,os
import numpy as np
import torch
from systems.b200_instruct_comparison.data import SYSTEM,user,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
HERE=ROOT/'experiments/b240_common_candidate_policy'
PROFILES=['fixed_scope','identity_focus','compact_focus']
def candidates(f,name):
 load=lambda exp:json.loads((ROOT/'experiments'/exp/'records'/f/name).read_text())
 fixed=load('b209_calibrated_page_budget');identity=load('b223_identity_search_calibration');compact=load('b242_compact_location_calibration');j=fixed['joint_answer'];assert j==identity['joint_answer']==compact['joint_answer']
 return fixed['id'],j,dict(fixed_scope=fixed['arms']['selected']['answer'].strip() or j,identity_focus=identity['arms']['direct_locate']['answer'].strip() or j,compact_focus=compact['answer'].strip() or j)
def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1);processor=reader.processor;model=reader.model;ids=[processor.tokenizer.encode(v,add_special_tokens=False) for v in ['A','B']];assert all(len(v)==1 for v in ids);ids=[v[0] for v in ids]
 source={r['id']:r for r in read(SOURCE/'splits/calibration/generation.jsonl')}
 for row in sorted(source.values(),key=lambda r:r['id'])[a.shard_index::a.num_shards]:
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-55:return
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name
  if dest.exists():continue
  qid,j,profiles=candidates(a.family,name);out={}
  for profile,b in profiles.items():
   same=j.strip()==b.strip();scores=[];orders=[];gpu=wall=0.
   for reverse in [False,True]:
    if same:scores.append(0.);continue
    messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user(row,j,b,reverse))];prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False);x=processor(text=[prompt],return_tensors='pt').to('cuda');length=int(x['input_ids'].shape[-1]);assert length<=8192,('Unexpected comparison context',qid,length)
    tick=time.perf_counter();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);torch.cuda.synchronize();start.record()
    with torch.inference_mode():logits=model(**x,use_cache=False,logits_to_keep=1).logits[0,-1,ids].float()
    end.record();torch.cuda.synchronize();seconds=start.elapsed_time(end)/1000;gpu+=seconds;wall+=time.perf_counter()-tick;delta=float(logits[1]-logits[0]);scores.append(-delta if reverse else delta);orders.append(dict(reverse=reverse,logits=logits.tolist(),tokens=length,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),gpu_seconds=seconds))
   out[profile]=dict(score=float(np.mean(scores)),identical_guard=same,orders=orders,prefill_gpu_seconds=gpu,prefill_response_seconds=wall,candidate=b)
  atomic(dest,dict(id=qid,family=a.family,joint_answer=j,profiles=out,calibration_only=True,confirmation_used=False,public_base_no_adapter=True,online_teacher=False))
if __name__=='__main__':main()
