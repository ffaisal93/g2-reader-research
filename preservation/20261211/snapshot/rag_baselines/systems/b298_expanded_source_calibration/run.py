"""Expand training-validation calibration, without changing any fitted head.

All source documents, including retrieval distractors, are disjoint from FIT
and the current64 CHECK questions. This is previously used development data,
not a new final test. Existing J/T/R are exact control reuses; only matched
fusion and frozen source features are newly collected.
"""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from peft import PeftModel
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b292_trained_source_critic.data import HERE as CRITIC
from systems.b292_trained_source_critic.core import score
from systems.b278_pointwise_source_choice.run import prefix_only
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import context,PROMPTS,BASE_SYSTEM,parse_page_ids,answer
from systems.b104_visdom_reader.run_visdom import reader_prompt,GENERIC_QA_PROMPT,extract_sections,combine_prompt,final_answer
HERE=ROOT/'experiments/b298_expanded_source_calibration'
OLD=ROOT/'experiments/b282_frozen_source_pool_check'
HEADS=ROOT/'experiments/b297_expert_readout_repair'

def docs(r):return {r['source_group_id']}|{p['document_id'] for p in r['candidate_pages']}|{c['document_id'] for c in r['policy_chunks']}
def prepare():
 rows=read(HERE/'CLEAN_METADATA_CANDIDATES.jsonl');oldrows=read(CRITIC/'data/q3.jsonl');fit=[r for r in oldrows if r['split']=='fit'];split=json.loads((CRITIC/'CALIBRATION_SPLIT.json').read_text());check=[r for r in oldrows if r['id'] in split['check_ids']];fitdocs=set().union(*(docs(r) for r in fit));checkdocs=set().union(*(docs(r) for r in check))
 bad={r['id'] for r in json.loads((ROOT/'experiments/b274_source_view_operator_probe/PRIMARY_CONSISTENCY_CAVEAT.json').read_text())['examples']};bad.add(json.loads((ROOT/'experiments/b274_source_view_operator_probe/MANUAL_SOURCE_TABLE_CHECK.json').read_text())['id']);norm=lambda q:' '.join(q.lower().split());blocked_questions={norm(r['question']) for r in oldrows};rows=[r for r in rows if r['id'] not in bad and norm(r['question']) not in blocked_questions]
 assert all(r['dataset']=='spiqa_native_train' or (r['dataset']=='qasper_native' and r.get('public_split') in ['train','dev']) for r in rows)
 caldocs=set().union(*(docs(r) for r in rows));assert not caldocs&fitdocs and not caldocs&checkdocs
 gold={}
 for pool in ['fit','calibration']:
  gold.update({r['question_id']:r for r in read(ROOT/'experiments/b156_native_source_clean_policy/splits'/pool/'diagnostic.jsonl')})
 for family in ['q3','q35','gemma4_e4b']:
  clean=[]
  for r in rows:
   stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json'
   if r['pool']=='calibration':
    v=json.loads((OLD/'records'/family/stem).read_text());assert v['complete'];answers=dict(joint=v['priority_answer'],text=v['stages']['text']['answer'],refined=v['full_answer'])
   else:
    actor=json.loads((ROOT/'experiments/b286_representative_training_actors/records'/family/stem).read_text());assert actor['complete'];answers={a:actor['arms'][a]['answer'] for a in ['joint','text']}
    if family in ['q3','q35']:
     bank=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/fit'/family/stem).read_text());assert bank['complete'] and bank['joint_answer']==answers['joint'];answers['refined']=bank['reference_answer'] or answers['joint']
   clean.append(dict(id=r['id'],question=r['question'],candidate_pages=r['candidate_pages'],policy_chunks=r['policy_chunks'],curriculum='native_calibration',stratum=r['stratum'],source_group_id=r['source_group_id'],source_pool=r['pool'],answers=answers))
  write(HERE/'inputs'/(family+'.jsonl'),clean)
  # Reuse only eligible partials with the exact same old clean-input identity.
  prior=HERE/'legacy_mixed_pool/inputs'/(family+'.jsonl');prior={r['id']:r for r in read(prior)} if prior.exists() else {}
  for r in clean:
   q=r['id'];p=HERE/'legacy_mixed_pool/records'/family/(hashlib.sha256(q.encode()).hexdigest()+'.json')
   if q in prior and p.exists() and {k:v for k,v in r.items() if k!='source_pool'}==prior[q]:
    v=json.loads(p.read_text());v['complete']=False;v['retained_eligible_pre_fence_stages_only']=True;atomic(HERE/'records'/family/p.name,v)
 write(HERE/'DIAGNOSTIC.jsonl',[gold[r['id']] for r in rows]);write(HERE/'CLEAN_INCLUDED_METADATA.jsonl',rows)
 atomic(HERE/'PROTOCOL.json',dict(n=len(rows),models=3,all_actual_sources_disjoint_from_critic_fit_and_current_check=True,fit_source_documents=len(fitdocs),extra_calibration_documents=len(caldocs),check_source_documents=len(checkdocs),public_train_dev_only=True,public_test_and_unknown_eval_sources_excluded=True,known_defective_questions_excluded=True,normalized_question_overlap_with_critic_fit_and_validation_excluded=True,prior_project_development_use=True,not_fresh_confirmation=True,all_source_heads_already_frozen=True,no_new_weight_updates=True,no_question_or_quality_selected_subset=True,purpose='Reduce selection noise using all eligible existing source-disjoint train/dev calibration questions; do not pick a configuration retrospectively on CHECK.',new_generations='Matched512-cap fusion plus missing Gemma planning controls only.',new_features='Frozen B292 adapter and base features; reuse fitted B297 heads without fitting.',online_teacher=False,main_table_changes=False))
 print(str(len(rows))+' extra train/dev validation questions, actual-source and normalized-question checks pass')

def extract(reader,model,head,row):
 with model.disable_adapter():_,state=prefix_only(reader,VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'])
 texts=[];indices={}
 for arm in ['joint','text','refined','fusion']:
  t=row['answers'][arm]
  if t not in texts:texts.append(t)
  indices[arm]=texts.index(t)
 hidden={};adapted=[];frozen=[];prob=[];baseprob=[]
 def hook(module,inputs):hidden['value']=inputs[0].detach().float().cpu().numpy().copy()
 h=head.register_forward_pre_hook(hook)
 try:
  for text in texts:
   v=score(reader,head,state,row['question'],text);adapted.append(hidden['value']);prob.append(v['quality_probabilities'])
   with model.disable_adapter():v=score(reader,head,state,row['question'],text)
   frozen.append(hidden['value']);baseprob.append(v['quality_probabilities'])
 finally:h.remove();del state
 return dict(adapted=np.asarray(adapted),frozen=np.asarray(frozen)),dict(unique_answers=texts,arm_indices=indices,old_probabilities=prob,old_head_without_adapter_probabilities=baseprob)

def collect(a):
 from systems.b138_state_aware_cascade.runner import Reader
 rows=read(HERE/'inputs'/(a.family+'.jsonl'))[a.shard_index::a.num_shards];reader=None;model=None;head=None
 for row in rows:
  stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'records'/a.family/(stem+'.json');v=json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'],family=a.family,stages={},complete=False)
  if v['complete']:continue
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
  if reader is None:
   reader=Reader(a.family,a.model);folder=CRITIC/'training'/a.family;model=PeftModel.from_pretrained(reader.model,str(folder/'adapter'),is_trainable=False).eval();model.requires_grad_(False);head=torch.nn.Linear(int(reader.norm.weight.shape[0]),3,device='cuda',dtype=torch.float32);head.load_state_dict(torch.load(folder/'quality_head.pt',map_location='cuda',weights_only=True));head.eval().requires_grad_(False)
   # One immutable earlier validation input is a numerical implementation
   # preflight only; no quality outcome participates in it.
   control=next(r for r in read(HEADS/'inputs'/(a.family+'.jsonl')) if r['split']=='validation');cstem=hashlib.sha256(control['id'].encode()).hexdigest();expected=np.load(HEADS/'features'/a.family/(cstem+'.npz'));cm=json.loads((HEADS/'features'/a.family/(cstem+'.json')).read_text());got,meta=extract(reader,model,head,control);assert meta['arm_indices']==cm['arm_indices'];assert all(np.array_equal(got[k],expected[k]) for k in ['adapted','frozen']),'Source-feature implementation changed'
  def call(k,user,pages=None):
   if k not in v['stages']:
    with model.disable_adapter():v['stages'][k]=reader.generate('',user,pages,cap=512)[0]
    atomic(dest,v)
   return v['stages'][k]['answer']
  answers=dict(row['answers'])
  if 'refined' not in answers:
   def plan(k,system,user,pages=None,cap=512):
    key='plan_'+k
    if key not in v['stages']:
     with model.disable_adapter():v['stages'][key]=reader.generate(system,user,pages,cap=cap)[0]
     atomic(dest,v)
    return v['stages'][key]['answer']
   search=plan('search',PROMPTS['search'],'Original question: '+row['question'],cap=160)
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
   located=plan('locate',PROMPTS['locate'],'Original question: '+row['question']+'\nEvidence request: '+search,row['candidate_pages'],192);ids=parse_page_ids(located,[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']]
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
   ground=plan('ground',PROMPTS['ground'],'Question: '+row['question'],[p for p in row['candidate_pages'] if p['id'] in ids],320)
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
   solved=plan('solve',BASE_SYSTEM,'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+answers['joint']+'\n\nGrounded visual evidence note:\n'+ground);answers['refined']=answer(solved) or answers['joint']
  cached=ROOT/'experiments/b156_native_source_clean_policy/prefix'/row['source_pool']/a.family/(stem+'.json')
  if 'visual' not in v['stages'] and a.family in ['q3','gemma4_e4b'] and cached.exists():
   old=json.loads(cached.read_text());assert old['question']==row['question'] and old['candidate_pages']==row['candidate_pages'] and old['generation']['max_tokens']==512 and old['prefix']=='visual';v['stages']['visual']=old['generation'];v['exact_visual_reuse']=True;atomic(dest,v)
  visual=call('visual',reader_prompt(row['question'],GENERIC_QA_PROMPT,'visual'),row['candidate_pages'])
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
  text=call('text',reader_prompt(row['question'],GENERIC_QA_PROMPT,'text',context(row['policy_chunks'])))
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
  fusion=call('fusion',combine_prompt(row['question'],extract_sections(visual),extract_sections(text)))
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
  full=dict(row,answers=dict(answers,fusion=final_answer(fusion).strip()));features,meta=extract(reader,model,head,full);assert np.isfinite(features['adapted']).all() and np.isfinite(features['frozen']).all()
  dest.parent.mkdir(parents=True,exist_ok=True)
  with dest.with_suffix('.npz.tmp').open('wb') as stream:np.savez(stream,**features)
  dest.with_suffix('.npz.tmp').replace(dest.with_suffix('.npz'))
  v.update(meta);v.update(complete=True,answers=full['answers'],input_sha256=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(),feature_file_sha256=hashlib.sha256(dest.with_suffix('.npz').read_bytes()).hexdigest(),source_feature_preflight_bit_exact=True,no_weight_updates=True,not_actual_serving_cost=True);atomic(dest,v);print(json.dumps(dict(id=row['id'],family=a.family,complete=True)),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=32);a=p.parse_args();prepare() if a.phase=='prepare' else collect(a)
