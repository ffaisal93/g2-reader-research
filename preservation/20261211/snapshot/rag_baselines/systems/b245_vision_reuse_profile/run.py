"""FIT8/model read-only vision timing: test whether exact reuse is worthwhile."""
import argparse,hashlib,json,os,time
import torch
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,context,answer,parse_page_ids
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b244_supported_raw_text_editor.data import ROOT,SOURCE
HERE=ROOT/'experiments/b245_vision_reuse_profile'
def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();rows=sorted(read(SOURCE/'splits/fit/generation.jsonl'),key=lambda r:hashlib.sha256(('vision-reuse245'+r['id']).encode()).hexdigest())[:8];reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1);mods=[(n,m) for n,m in reader.model.named_modules() if n.endswith('.visual')];assert len(mods)==1,[(n,type(m).__name__) for n,m in mods];events=[]
 def begin(m,args):
  s=torch.cuda.Event(enable_timing=True);e=torch.cuda.Event(enable_timing=True);s.record();events.append((s,e))
 def end(m,args,out):events[-1][1].record()
 hooks=[mods[0][1].register_forward_pre_hook(begin),mods[0][1].register_forward_hook(end)]
 def gen(sys,text,pages,cap):
  events.clear();value=reader.generate(sys,text,pages,cap)[0];torch.cuda.synchronize();value['vision_seconds']=sum(s.elapsed_time(e)/1000 for s,e in events);value['vision_forwards']=len(events);assert len(events)==(1 if pages else 0),(len(events),bool(pages));return value
 try:
  for row in rows[a.shard_index::a.num_shards]:
   name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name
   if dest.exists():continue
   old=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/fit'/a.family/name).read_text());q=row['question'];phases={}
   for phase in ['warmup','measured']:
    v={};v['joint']=gen(VISUAL_PRIORITY,'Question: '+q+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'],512);v['search']=gen(PROMPTS['search'],'Original question: '+q,None,160);v['locate']=gen(PROMPTS['locate'],'Original question: '+q+'\nEvidence request: '+v['search']['answer'],row['candidate_pages'],192);ids=parse_page_ids(v['locate']['answer'],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']];v['ground']=gen(PROMPTS['ground'],'Question: '+q,[p for p in row['candidate_pages'] if p['id'] in ids],320);v['solve']=gen(BASE_SYSTEM,'Original question:\n'+q+'\n\nDirect answer draft from images and supporting text:\n'+v['joint']['answer']+'\n\nGrounded visual evidence note:\n'+v['ground']['answer'],None,512);phases[phase]=v
   checks=dict(joint_parity=phases['measured']['joint']['answer']==old['joint_answer'],role_parity=all(phases['measured'][k]['answer']==old['stages'][k]['answer'] for k in ['search','locate','ground','solve']),warmup_parity=all(phases['measured'][k]['answer']==phases['warmup'][k]['answer'] for k in phases['measured']));total=sum(v['generation_gpu_seconds'] for v in phases['measured'].values());reusable=phases['measured']['locate']['vision_seconds']+(phases['measured']['ground']['vision_seconds'] if len(ids)==5 else 0.);atomic(dest,dict(id=row['id'],family=a.family,phases=phases,checks=checks,ground_full_same_batch=len(ids)==5,vision_module=mods[0][0],pipeline_generation_gpu_seconds=total,potential_same_batch_vision_seconds=reusable,upper_bound_saving_percent=100*reusable/total,actual_reuse_not_implemented=True,training_only=True,confirmation_used=False));assert all(checks.values()),checks
 finally:
  for hook in hooks:hook.remove()
if __name__=='__main__':main()
