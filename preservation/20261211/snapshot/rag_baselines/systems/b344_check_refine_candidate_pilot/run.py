"""One source prefix, deduplicated frozen checks and exact existing-stage reuse."""
import argparse,os,time,fcntl,math
from systems.b344_check_refine_candidate_pilot.common import *

def stage_request(family,key,system,user,pages,cap):
 return dict(family=family,key=key,system=system,user=user,pages=[dict(id=p['id'],path=p['path']) for p in pages or []],cap=cap,temperature=0,seed=0,thinking=False)

def stages_from(record,method):
 if not record:return {}
 return {s['stage']:s for s in record.get('modes',{}).get(method,{}).get('trace',[])}

def existing(row,family):
 def load(exp,category='full'):
  path=ROOT/'experiments'/exp/category/family/stem(row)
  return (json.loads(path.read_text()),path) if path.exists() else ({},None)
 current,cp=load('b339_complete_model_suite');visual,vp=load('b331_matched_baselines');combined,tp=load('b334_bge7')
 c=stages_from(current,'check_refine');v=stages_from(visual,'visual_rag');rv=stages_from(visual,'dr_v');rvt=stages_from(combined,'dr_vt')
 mapping={}
 for name in ['joint','text']:
  if name in c:mapping[name]=(c[name],cp)
 if 'direct_visual' in v:mapping['visual']=(v['direct_visual'],vp)
 for name in ['search','locate','ground']:
  if name in c:mapping[name]=(c[name],cp)
  elif name in rv:mapping[name]=(rv[name],vp)
 if 'solve' in c:mapping['refined_joint']=(c['solve'],cp)
 if 'solve' in rv:mapping['refined_visual']=(rv['solve'],vp)
 if 'solve' in rvt:mapping['refined_visual_text']=(rvt['solve'],tp)
 return mapping,current.get('modes',{}).get('check_refine')

def process(row,family,pair):
 from systems.b183_joint_cheap_control.run import BASE,VISUAL_PRIORITY
 from systems.b138_state_aware_cascade.runner import DIRECT
 from systems.b139_shared_prefix_controller.run import context,PROMPTS,BASE_SYSTEM,parse_page_ids,answer
 from systems.b126_b116_text_supplement.run import SOLVER,TEXT_SYSTEM
 from systems.b323_drvt_completion.run import parse_answer
 from systems.b329_split_vllm_critic.run import source_prefill
 from systems.b334_bge7.retrieval import Corpus
 bank_path=HERE/'banks'/family/stem(row);bank=json.loads(bank_path.read_text()) if bank_path.exists() else dict(id=row['id'],stages={})
 imported,old=existing(row,family);q=row['question'];pages=row['candidate_pages'];ctx=context(row['policy_chunks'])
 def call(key,system,user,pages=None,cap=512,allow_import=True):
  request=stage_request(family,key,system,user,pages,cap);digest=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
  if key in bank['stages']:
   assert bank['stages'][key]['request_sha256']==digest,(row['id'],key)
   return bank['stages'][key]['value']['answer']
  if allow_import and key in imported:
   value,path=imported[key];assert value['max_tokens']==cap,(key,value.get('max_tokens'),cap)
   origin=dict(reused=True,file=str(path),file_sha256=sha(path),role=key)
  else:
   pair.cache_salt='344:'+family+':'+row['id']+':'+key
   value=pair.call(0,key,system,user,pages,cap);origin=dict(reused=False)
  bank['stages'][key]=dict(value=value,request=request,request_sha256=digest,origin=origin);atomic(bank_path,bank)
  return value['answer']
 answers=dict(joint=call('joint',VISUAL_PRIORITY,'Question: '+q+'\n\nRetrieved supporting text chunks:\n'+ctx,pages),
  text=call('text',BASE,'Question: '+q+'\n\nRetrieved supporting text chunks:\n'+ctx),
  visual=call('visual',DIRECT,'Question: '+q,pages,256))
 # A fresh source state is required for each question. Saved critic scores are
 # reused only inside this question after an actual forward pass.
 state,prefill=pair.pilot_prefill(row) if hasattr(pair,'pilot_prefill') else source_prefill(pair.root,row,pair.adapted);scores={};score_trace=[]
 def score(body):
  if body not in scores:
   value=pair.verify(state,q,body,'pilot_source_check')
   assert math.isfinite(value['ranking_score']) and all(0<=p<=1 for p in value['quality_probabilities']),('Invalid checker scores',row['id'])
   value.pop('hidden',None);scores[body]=value;score_trace.append(value)
  return scores[body]
 for body in answers.values():score(body)
 refined_cache={};refinement_traces={}
 def refine(kind):
  if kind in refined_cache:return refined_cache[kind]
  anchor='joint' if kind=='joint' else 'visual';key='refined_'+kind
  # Existing generation has the identical anchored Edit request. Reusing its
  # result avoids recomputing Search/Locate/Ground and optional text grounding.
  if key in imported:
   value,path=imported[key];record=json.loads(path.read_text())
   method='check_refine' if kind=='joint' else ('dr_vt' if kind=='visual_text' else 'dr_v')
   original=stages_from(record,method);draft=original['joint' if kind=='joint' else 'direct_visual']['answer']
   if draft!=answers[anchor]:
    del imported[key];return refine(kind)
   if kind=='joint':user='Original question:\n'+q+'\n\nDirect answer draft from images and supporting text:\n'+draft+'\n\nGrounded visual evidence note:\n'+original['ground']['answer']
   else:user='Original question:\n'+q+'\n\nDirect visual answer draft:\n'+draft+'\n\nGrounded evidence note:\n'+original['ground']['answer']
   if kind=='visual_text':user+='\n\nSupplementary textual evidence (missing requested items only):\n'+original['text_ground']['answer']
   raw=call(key,SOLVER if kind=='visual_text' else BASE_SYSTEM,user)
   refinement_traces[kind]=[original[k] for k in ['search','locate','ground']+(['text_ground'] if kind=='visual_text' else [])]+[value]

  else:
   search=call('search',PROMPTS['search'],'Original question: '+q,cap=160)
   locate=call('locate',PROMPTS['locate'],'Original question: '+q+'\nEvidence request: '+search,pages,192)
   ids=parse_page_ids(locate,[p['id'] for p in pages]) or [p['id'] for p in pages]
   ground=call('ground',PROMPTS['ground'],'Question: '+q,[p for p in pages if p['id'] in ids],320)
   if kind=='joint':user='Original question:\n'+q+'\n\nDirect answer draft from images and supporting text:\n'+answers[anchor]+'\n\nGrounded visual evidence note:\n'+ground
   else:user='Original question:\n'+q+'\n\nDirect visual answer draft:\n'+answers[anchor]+'\n\nGrounded evidence note:\n'+ground
   if kind=='visual_text':
    if row['dataset'] not in pair.pilot_corpora:pair.pilot_corpora[row['dataset']]=Corpus(row['dataset'])
    chunks=pair.pilot_corpora[row['dataset']].for_pool(row['allowed_documents']).retrieve(search)
    note=call('text_ground',TEXT_SYSTEM,'Original question:\n'+q+'\n\nEvidence request generated by B82 SEARCH:\n'+search+'\n\nRetrieved chunks:\n'+context(chunks))
    user+='\n\nSupplementary textual evidence (missing requested items only):\n'+note
   raw=call(key,SOLVER if kind=='visual_text' else BASE_SYSTEM,user)
   refinement_traces[kind]=[bank['stages'][k]['value'] for k in ['search','locate','ground']+(['text_ground'] if kind=='visual_text' else [])+[key]]
  body=(answer(raw) if kind=='joint' else parse_answer(raw)) or answers[anchor]
  refined_cache[kind]=body;answers[key]=body;score(body);return body
 modes={}
 for variant,spec in VARIANTS.items():
  initial=choose(spec['initial'],answers,scores);expanded=score(answers[initial])['minimum_quality']<pair.config['threshold'];available=list(spec['initial'])
  if expanded:
   kind=spec['refine'];refine(kind);available.append('refined_'+kind)
   selected=choose_final(available,answers,scores)
  else:selected=initial
  generation=[bank['stages'][a]['value'] for a in spec['initial']]+(refinement_traces[spec['refine']] if expanded else [])
  checked=list(dict.fromkeys([answers[a] for a in spec['initial']]+([answers['refined_'+spec['refine']]] if expanded else [])))
  modes[variant]=dict(generation_calls_proxy=len(generation),checker_calls_proxy=len(checked),generation_work_seconds_proxy=sum(v['wall_seconds'] for v in generation),checker_work_seconds_proxy=prefill['wall_seconds']+sum(scores[b]['wall_seconds'] for b in checked),answer=answers[selected],selected=selected,initial_selected=initial,refinement_executed=bool(expanded),threshold=pair.config['threshold'])
 # Static answer controls cost no extra calls when an exact old stage exists.
 for name in ['joint','visual','text']:modes['draft_'+name]=dict(answer=answers[name])
 for kind in (['visual','visual_text'] if getattr(pair,'pilot_static_refinements',True) else []):
  if 'refined_'+kind in imported:modes['always_refine_'+kind]=dict(answer=refine(kind))
 del state
 parity=None
 if old and 'current_jt' in modes:
  parity=dict(answer_equal=modes['current_jt']['answer']==old['answer'],refinement_equal=modes['current_jt']['refinement_executed']==old['refinement_executed'])
 result=dict(id=row['id'],dataset=row['dataset'],family=family,modes=modes,answers=answers,scores=scores,source_prefill=prefill,
  check_trace=score_trace,current_reference_parity=parity,original_current_answer=old['answer'] if old else None,complete=True,reference_blind=True,checker_retrained=bool(getattr(pair,'pilot_checker_retrained',False)),
  common_full_visual_text_checker=getattr(pair,'pilot_checker_view','vt')=='vt',diagnostic_stage_reuse=True,no_fresh_online_latency_claim=True,
  source_config_sha256=sha(getattr(pair,'pilot_config_path',ROOT/'experiments/b328_compiled_source_policy/frozen'/(family+'.json'))))
 atomic(HERE/'full'/family/stem(row),result)


def main(args):
 from systems.b330_scope_deployment.collect import make_pair
 rows=read(HERE/('SMOKE_INPUTS.jsonl' if args.smoke else 'INPUTS.jsonl'))
 rows=rows[args.worker::4] if args.smoke else rows[args.batch*4+args.worker::BATCHES*4]
 missing=[r for r in rows if not (HERE/'full'/args.family/stem(r)).exists()]
 if not missing:return
 pair=make_pair(args.family,str(model_path(args.family)),'split',args.endpoint);pair.pilot_corpora={};pair.cache_salt='344:setup'
 try:
  for row in missing:
   if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-180:break
   with (HERE/'locks'/args.family/(stem(row)+'.lock')).open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if not (HERE/'full'/args.family/stem(row)).exists():process(row,args.family,pair)
 finally:pair.pool.shutdown();pair.cache_pool.shutdown()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--batch',type=int,default=0);p.add_argument('--worker',type=int,default=0);p.add_argument('--endpoint',required=True);p.add_argument('--smoke',action='store_true');main(p.parse_args())
