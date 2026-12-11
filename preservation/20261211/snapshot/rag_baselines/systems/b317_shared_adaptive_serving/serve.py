"""Actual conditional execution of the common learned policy; no timing replay."""
import argparse,hashlib,itertools,json,os,socket,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from peft import PeftModel
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b293_late_source_comparison.serve import Pair as PreviousPair
from systems.b138_state_aware_cascade.runner import Reader
from systems.b139_shared_prefix_controller.run import context,PROMPTS,BASE_SYSTEM,parse_page_ids,answer
from systems.b183_joint_cheap_control.run import BASE,VISUAL_PRIORITY
from systems.b292_trained_source_critic.core import forward
HERE=ROOT/'experiments/b317_shared_adaptive_serving';ROLE=ROOT/'experiments/b309_all_expert_source_critic';CRITIC=ROOT/'experiments/b292_trained_source_critic'
class Pair(PreviousPair):
 def __init__(self,family,path):
  self.family=family;self.config=json.loads((HERE/'frozen'/(family+'.json')).read_text())
  for key,sha,tail in [('adapter','adapter_sha256','adapter_model.safetensors'),('absolute_head','absolute_sha256',None),('ranking_head','ranking_sha256',None)]:
   p=Path(self.config[key]);p=p/tail if tail else p;assert hashlib.sha256(p.read_bytes()).hexdigest()==self.config[sha]
  with torch.cuda.device(0):
   self.root=Reader(family,path);self.adapted=PeftModel.from_pretrained(self.root.model,self.config['adapter'],is_trainable=False).eval();self.adapted.requires_grad_(False);v=torch.load(self.config['absolute_head'],map_location='cuda',weights_only=True);self.head=torch.nn.Linear(v['weight'].shape[1],3,device='cuda',dtype=v['weight'].dtype);self.head.load_state_dict(v);self.head.eval().requires_grad_(False);self.rank=torch.load(self.config['ranking_head'],map_location='cuda',weights_only=True)
  with torch.cuda.device(1):self.other=Reader(family,path)
  self.graphs=[];self.pool=ThreadPoolExecutor(max_workers=2)
 def verify(self,state,question,text,stage):
  with torch.cuda.device(0):
   captured={}
   def hook(module,inputs):captured['h']=inputs[0].detach()
   handle=self.head.register_forward_pre_hook(hook);start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);tick=time.perf_counter();start.record()
   try:
    with torch.inference_mode():
     if self.config['feature']=='frozen':
      with self.adapted.disable_adapter():logits=forward(self.root,self.head,state,question,text)
     else:logits=forward(self.root,self.head,state,question,text)
     rank=torch.nn.functional.linear(captured['h'].to(self.rank['weight'].dtype),self.rank['weight'],self.rank['bias']).mean();prob=torch.sigmoid(logits);p=prob.cpu().tolist();u=float(rank.cpu());hidden=captured['h'].float().cpu().numpy().copy();end.record();torch.cuda.synchronize()
   finally:handle.remove()
   return dict(stage=stage,quality_probabilities=p,minimum_quality=min(p),ranking_score=u,gpu_seconds=start.elapsed_time(end)/1000,wall_seconds=time.perf_counter()-tick,hidden=hidden.tolist(),no_new_image_encoding=True,source_cache_copy_and_both_heads_in_timing=True,generated_tokens=0)
 def execute(self,row,mode):
  tick=time.perf_counter();trace=[];scores={};seen={}
  if mode=='joint':
   j,_=self.joint(row,False);return dict(answer=j['answer'],route=0,trace=[j],scores={},wall_seconds=time.perf_counter()-tick,gpu_seconds=j['generation_gpu_seconds'],refinement_executed=False)
  if mode=='reference':
   jf=self.pool.submit(self.joint,row,False)
   def plan():
    s=self.call(1,'search',PROMPTS['search'],'Original question: '+row['question'],None,160);l=self.call(1,'locate',PROMPTS['locate'],'Original question: '+row['question']+'\nEvidence request: '+s['answer'],row['candidate_pages'],192);ids=parse_page_ids(l['answer'],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']];g=self.call(1,'ground',PROMPTS['ground'],'Question: '+row['question'],[p for p in row['candidate_pages'] if p['id'] in ids],320);draft=jf.result()[0]['answer'];solve=self.call(1,'solve',BASE_SYSTEM,'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+g['answer']);return [s,l,g,solve],answer(solve['answer']) or draft
   pf=self.pool.submit(plan);j,_=jf.result();steps,final=pf.result();trace=[j]+steps;return dict(answer=final,route=2,trace=trace,scores={},wall_seconds=time.perf_counter()-tick,gpu_seconds=sum(v['generation_gpu_seconds'] for v in trace),refinement_executed=True,full_reference_planning_overlaps_joint=True)
  assert mode=='adaptive';jf=self.pool.submit(self.joint,row,True)
  def search_text():
   s=self.call(1,'search',PROMPTS['search'],'Original question: '+row['question'],None,160);t=self.call(1,'text',BASE,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']));return s,t
  tf=self.pool.submit(search_text);j,state=jf.result();search,text=tf.result();trace=[j,search,text];candidates={0:j['answer'],1:text['answer']};reuse={}
  def judge(k):
   body=candidates[k]
   if body not in seen:seen[body]=self.verify(state,row['question'],body,'critic_'+str(k));trace.append(seen[body])
   else:reuse[str(k)]=next(str(i) for i in scores if candidates[i]==body)
   scores[k]=dict(quality_probabilities=seen[body]['quality_probabilities'],minimum_quality=seen[body]['minimum_quality'],ranking_score=seen[body]['ranking_score']);return scores[k]
  judge(0);judge(1);base=max([0,1] if text['answer'].strip() else [0],key=lambda k:(scores[k]['ranking_score'],-k));refined=scores[base]['minimum_quality']<self.config['threshold']
  if refined:
   l=self.call(1,'locate',PROMPTS['locate'],'Original question: '+row['question']+'\nEvidence request: '+search['answer'],row['candidate_pages'],192);trace.append(l);ids=parse_page_ids(l['answer'],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']];g=self.call(1,'ground',PROMPTS['ground'],'Question: '+row['question'],[p for p in row['candidate_pages'] if p['id'] in ids],320);trace.append(g);s=self.call(1,'solve',BASE_SYSTEM,'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+j['answer']+'\n\nGrounded visual evidence note:\n'+g['answer']);trace.append(s);candidates[2]=answer(s['answer']) or j['answer'];judge(2);available=[k for k in candidates if candidates[k].strip()];route=max(available,key=lambda k:(scores[k]['ranking_score'],-k)) if available else 0
  else:route=base
  del state
  return dict(answer=candidates[route],route=route,trace=trace,scores=scores,source_score_exact_duplicate_reuse=reuse,refinement_executed=refined,wall_seconds=time.perf_counter()-tick,gpu_seconds=sum(v.get('generation_gpu_seconds',v.get('gpu_seconds',0.)) for v in trace),source_snapshot_in_joint_timing=True,all_attempted_work_included=True,no_online_teacher=True,no_question_id_in_decision=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=16);p.add_argument('--limit',type=int,default=64);p.add_argument('--tag',default='native');a=p.parse_args();split=json.loads((CRITIC/'CALIBRATION_SPLIT.json').read_text());allrows=[r for r in read(CRITIC/'data'/(a.family+'.jsonl')) if r['id'] in split['check_ids']];allrows.sort(key=lambda r:hashlib.sha256(('serve317'+r['id']).encode()).hexdigest());allrows=allrows[:a.limit];assigned=allrows[a.shard_index::a.num_shards];destroot=HERE/'serving'/a.tag/a.family
 if not assigned or all((destroot/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in assigned):return
 pair=Pair(a.family,a.model);warm=[r for r in read(CRITIC/'data'/(a.family+'.jsonl')) if r['id'] in split['selection_ids']];wr=warm[a.shard_index%len(warm)];wr={k:wr[k] for k in ['question','candidate_pages','policy_chunks']}
 for mode in ['reference','adaptive','joint']:pair.execute(wr,mode)
 orders=list(itertools.permutations(['reference','adaptive','joint']));feature=pair.config['feature'];abshead=torch.load(pair.config['absolute_head'],map_location='cpu',weights_only=True);rankhead=torch.load(pair.config['ranking_head'],map_location='cpu',weights_only=True)
 for index in range(a.shard_index,len(allrows),a.num_shards):
  r=allrows[index];filename=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=destroot/filename
  if dest.exists():continue
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-80:break
  row={k:r[k] for k in ['question','candidate_pages','policy_chunks']};order=orders[index%len(orders)];modes={name:pair.execute(row,name) for name in order}
  # Expected answers/hidden states/decisions enter only after actual execution.
  old=json.loads((ROOT/'experiments/b288_full_reference_controls/records'/a.family/filename).read_text());m=json.loads((ROLE/'features'/a.family/filename).read_text());z=np.load(ROLE/'features'/a.family/filename.replace('.json','.npz'));h=np.array([z[feature][m['arm_indices'][arm]] for arm in ['joint','text','refined']]);prob=torch.sigmoid(torch.nn.functional.linear(torch.tensor(h,dtype=abshead['weight'].dtype),abshead['weight'],abshead['bias'])).numpy();u=(h@rankhead['weight'].numpy().T).mean(1);base=int(np.argmax(u[:2])) if r['answers']['text'].strip() else 0;expand=bool(prob[base].min()<pair.config['threshold']);expected_bodies=[r['answers']['joint'],r['answers']['text'],old['answer']];available=[0,1,2] if expand else [base];available=[k for k in available if expected_bodies[k].strip()] or [0];expected_route=max(available,key=lambda k:(u[k],-k));ref={v['stage']:v['answer'] for v in modes['reference']['trace']};checks=dict(reference_answer_byte_exact=modes['reference']['answer']==old['answer'],reference_J_byte_exact=ref['joint']==r['answers']['joint'],standalone_J_byte_exact=modes['joint']['answer']==r['answers']['joint'],adaptive_route_parity=modes['adaptive']['route']==expected_route,adaptive_expansion_parity=modes['adaptive']['refinement_executed']==expand,adaptive_answer_byte_exact=modes['adaptive']['answer']==expected_bodies[expected_route]);errors={}
  for k in ['search','locate','ground','solve']:checks['reference_'+k+'_byte_exact']=ref[k]==old['stages'][k]['answer']
  for v in modes['adaptive']['trace']:
   k=v['stage']
   if k in ref:checks[k+'_byte_exact']=v['answer']==ref[k]
   if k=='text':checks['T_byte_exact']=v['answer']==r['answers']['text']
   if k.startswith('critic_'):
    j=int(k.rsplit('_',1)[1]);err=float(np.max(np.abs(np.array(v['quality_probabilities'])-prob[j])));rankerr=float(abs(v['ranking_score']-u[j]));errors[k]=dict(probability_linf=err,rank_absolute=rankerr,hidden_linf=float(np.max(np.abs(np.array(v.pop('hidden'))-h[j]))));checks[k+'_probability_parity']=err<1e-5;checks[k+'_ranking_parity']=rankerr<1e-5
  checks={k:bool(v) for k,v in checks.items()}
  atomic(dest,dict(id=r['id'],family=a.family,order=order,modes=modes,checks=checks,numerical_errors=errors,actual_conditional_execution=True,cached_expected_data_consulted_only_after_execution=True,two_resident_replicas=True,graphs_enabled=False,host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'),cold_load_and_warmup_excluded=True,no_energy_or_throughput_claim=True));assert all(checks.values()),checks;print(json.dumps(dict(id=r['id'],family=a.family,checks=checks)),flush=True)
 pair.pool.shutdown()
if __name__=='__main__':main()
