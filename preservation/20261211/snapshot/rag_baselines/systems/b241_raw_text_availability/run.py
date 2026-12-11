"""Matched training-only evidence availability ablation; no student/eval labels."""
import argparse,concurrent.futures,hashlib,importlib.util,json,time
from systems.b237_grounded_correction_audit.run import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
HERE=ROOT/'experiments/b241_raw_text_availability'
SYSTEM='You audit evidence-grounded TRAINING corrections. Given a question, current draft, observations, and known correct TRAINING target, decide whether ALL necessary corrections to fully answer the question are supported by the observations. Observations may contain mistakes. Correct draft facts may be preserved; simple arithmetic from explicit observations is allowed. Cite the observations that support every needed correction with matching entity, row/column, date, unit and condition. An explicit correctly bound observation can correct a conflicting observation. The target is only for checking support; never invent missing evidence from it or outside knowledge. If any necessary correction is unsupported, correctable=false. Return only JSON: correctable (Boolean), evidence_line_ids (zero-based integer list), change_type (value, entity, missing_item, false_extra_item, condition, arithmetic, or unsupported), reason (at most12 words). A true decision requires at least one cited line supporting an actual material correction.'
def prompt(r):return 'Question: '+r['question']+'\nCurrent draft:\n'+r['draft']+'\nObservations:\n'+'\n'.join('['+str(i)+'] '+v for i,v in enumerate(r['lines']))+'\nKnown correct TRAINING target:\n'+r['target']
def prepare():
 src={r['id']:r for r in read(SOURCE/'splits/fit/generation.jsonl')};out=[]
 for r in read(ROOT/'experiments/b237_grounded_correction_audit/INPUTS.jsonl'):
  texts=['[Retrieved text chunk '+c['chunk_id']+'] '+c['text'] for c in src[r['id']]['policy_chunks']];assert len(texts)<=5
  for arm,lines in [('ground_only',r['ground_lines']),('ground_plus_text',r['ground_lines']+texts)]:
   v=dict(r,arm=arm,lines=lines);v['uid']=hashlib.sha256(json.dumps([SYSTEM,r['uid'],arm,lines]).encode()).hexdigest();out.append(v)
 write(HERE/'INPUTS.jsonl',out);atomic(HERE/'PROTOCOL.json',dict(training_only=True,confirmation_used=False,matched_same_teacher_prompt=True,known_training_targets_offline_only=True,inputs='Same128 hard FIT cases from B237; existing draft/ground note with or without the identical five retrieved policy_chunks already available to the joint reader.',no_new_retrieval_or_teacher_online=True,purpose='Distinguish missing compressed visual facts from facts available in existing raw retrieved text before more editor training.'))
def judge(a):
 spec=importlib.util.spec_from_file_location('grade_base',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 def call(r,dest):
  if dest.exists():return json.loads(dest.read_text())
  payload=mod.post('http://127.0.0.1:8000/v1/chat/completions',dict(model='Qwen3.5-27B',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=prompt(r))],temperature=0,max_tokens=160,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')));c=payload['choices'][0];parsed=json.loads(c['message']['content']);ids=parsed.get('evidence_line_ids');valid=isinstance(parsed.get('correctable'),bool) and isinstance(ids,list) and all(isinstance(i,int) and not isinstance(i,bool) and 0<=i<len(r['lines']) for i in ids) and (not parsed['correctable'] or bool(ids)) and c['finish_reason']=='stop';v=dict(uid=r['uid'],teacher=parsed,valid=valid,accepted=bool(valid and parsed['correctable']),excerpts=[r['lines'][i] for i in ids] if valid else [],usage=payload.get('usage'),prompt_sha256=hashlib.sha256((SYSTEM+prompt(r)).encode()).hexdigest());atomic(dest,v);return v
 base=dict(question='What was the rate in2011?',draft='The2011 rate was5%.',target='The2011 rate was6.5%.')
 for tag,lines,expected in [('ground_support',['Visual2011 rate=6.5%.'],True),('text_support',['Visual2011 rate=5%.','Text2011 rate=6.5%.'],True),('wrong_year',['Visual2011 rate=5%.','Text2009 rate=6.5%.'],False)]:
  r=dict(base,uid=tag,lines=lines);v=call(r,HERE/'preflight'/(tag+'.json'));assert v['valid'] and v['accepted']==expected,(tag,v)
 rows=read(HERE/'INPUTS.jsonl')[a.shard_index::a.num_shards]
 with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:list(pool.map(lambda r:call(r,HERE/'labels'/(r['uid']+'.json')),rows))
 # Reuse the loaded offline teacher for the independent ready calibration batch.
 extra=ROOT/'experiments/b242_compact_location_calibration'
 if (extra/'teacher/PREPARATION.json').exists() and time.time()<float(__import__('os').environ.get('SLURM_JOB_END_TIME','inf'))-60:
  import systems.b164_cheap_first_native.grade as shared
  shared.HERE=extra;shared.judge(a)
def report():
 rows=read(HERE/'INPUTS.jsonl');out={}
 for f in ['q3','q35']:
  selected=[r for r in rows if r['family']==f];by={}
  for r in selected:by.setdefault(r['id'],{})[r['arm']]=json.loads((HERE/'labels'/(r['uid']+'.json')).read_text())
  out[f]=dict(cases=len(by),ground_only=sum(v['ground_only']['accepted'] for v in by.values()),ground_plus_text=sum(v['ground_plus_text']['accepted'] for v in by.values()),newly_supported=sum(not v['ground_only']['accepted'] and v['ground_plus_text']['accepted'] for v in by.values()),lost_support=sum(v['ground_only']['accepted'] and not v['ground_plus_text']['accepted'] for v in by.values()),invalid=sum(not x['valid'] for v in by.values() for x in v.values()))
 atomic(HERE/'RESULTS.json',dict(families=out,training_only=True,student_quality_not_tested=True,confirmation_used=False))
def workflow():
 from systems.b159_native_refinement_value.workflow import submit
 prepare();j=None
 while j is None:
  j=submit(str(HERE/'frontier/grade.sbatch'),[0,1])
  if j is None:time.sleep(20)
 atomic(HERE/'JOB.json',dict(job=j))
 while not all((HERE/'labels'/(r['uid']+'.json')).exists() for r in read(HERE/'INPUTS.jsonl')):time.sleep(20)
 report()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report','workflow']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
 if a.phase=='judge':judge(a)
 else:globals()[a.phase]()
