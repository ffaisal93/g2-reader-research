"""Training-only audit: are missed answers repairable from existing notes?"""
import argparse,concurrent.futures,hashlib,importlib.util,json,time
from systems.b228_fused_keep_edit_solver.data import ROOT,SOURCE,BANK,KEYS
from systems.b156_native_source_clean_policy.native import read,write,atomic
HERE=ROOT/'experiments/b237_grounded_correction_audit'
SYSTEM='You are validating training supervision for an evidence-grounded answer editor. Given a question, current draft, existing visual grounding note and known correct TRAINING target, decide whether the draft can be corrected to fully answer the question using only facts already available in the draft and grounding note. At least one material correction or missing requested item must be explicitly supported by cited grounding lines with matching entity, row/column, date, unit and condition. Correct draft facts may be preserved. Simple arithmetic from explicit note values is allowed. The training target is for checking support: do not use it to invent missing evidence. If the note conflicts with the target, lacks a required correction, or needs outside knowledge, correctable must be false. Return only JSON: correctable (Boolean), ground_line_ids (zero-based integer list), change_type (value, entity, missing_item, false_extra_item, condition, arithmetic, or unsupported), reason (at most12 words). If correctable is true, ground_line_ids must cite at least one line that actually supports the necessary correction.'
def prompt(r):return 'Question: '+r['question']+'\nCurrent draft:\n'+r['draft']+'\nExisting grounding note:\n'+'\n'.join('[G'+str(i)+'] '+v for i,v in enumerate(r['ground_lines']))+'\nKnown correct training target:\n'+r['target']
def prepare():
 source={r['id']:r for r in read(SOURCE/'splits/fit/generation.jsonl')};gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};mapping=json.loads((BANK/'teacher/MAP.json').read_text());rows=[]
 for f in ['q3','q35']:
  pool={s:[] for s in ['prose','figure_or_table']}
  for p in (BANK/'states/fit'/f).glob('*.json'):
   r=json.loads(p.read_text());grades=[]
   for arm in ['joint','full']:
    uid=mapping['fit::'+f+'::'+arm+'::'+r['id']];g=json.loads((BANK/'teacher/primary'/(uid+'.json')).read_text())['judge'];grades.append(all(g[k] for k in KEYS))
   if any(grades):continue
   pool[source[r['id']]['stratum']].append(r)
  for s,candidates in pool.items():
   chosen=sorted(candidates,key=lambda r:hashlib.sha256(('ground-correction237'+f+r['id']).encode()).hexdigest())[:32];assert len(chosen)==32
   for r in chosen:
    g=gold[r['id']];lines=[v.strip() for v in r['stages']['ground']['answer'].splitlines() if v.strip()];uid=hashlib.sha256(json.dumps([r['id'],f,r['joint_answer'],lines,g['reference_answer']]).encode()).hexdigest();rows.append(dict(uid=uid,id=r['id'],family=f,stratum=s,source_group_id=r['source_group_id'],question=g['question'],draft=r['joint_answer'],ground_lines=lines,target=g['reference_answer']))
 write(HERE/'INPUTS.jsonl',rows);atomic(HERE/'PROTOCOL.json',dict(created_unix=time.time(),training_only=True,cases_each=64,strata_each=dict(prose=32,figure_or_table=32),selection='Fixed hash among FIT questions where neither cheap draft nor generated refinement was fully correct, factual and complete.',hypothesis='Fully correct model-generated EDIT targets were sparse (Q35 only36/512). Check whether trusted training reference targets can supply additional corrections supported by existing notes, rather than training on missing/incorrect evidence.',teacher_offline_only=True,no_student_training_launched=True,confirmation_used=False,ground_line_quotes_copied_by_code=True,preflight='Positive same-year value correction and negative wrong-year value binding; not training examples.'))
def judge():
 spec=importlib.util.spec_from_file_location('grade_base',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 def call(r,destination):
  if destination.exists():return json.loads(destination.read_text())
  payload=mod.post('http://127.0.0.1:8000/v1/chat/completions',dict(model='Qwen3.5-27B',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=prompt(r))],temperature=0,max_tokens=160,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')));c=payload['choices'][0];raw=c['message']['content'];parsed=json.loads(raw);ids=parsed.get('ground_line_ids');valid=isinstance(parsed.get('correctable'),bool) and isinstance(ids,list) and all(isinstance(i,int) and not isinstance(i,bool) and 0<=i<len(r['ground_lines']) for i in ids) and (not parsed['correctable'] or len(ids)>0) and c['finish_reason']=='stop';value=dict(uid=r['uid'],teacher=parsed,valid=valid,accepted=bool(valid and parsed['correctable']),ground_excerpts=[r['ground_lines'][i] for i in ids] if valid else [],raw=raw,usage=payload.get('usage'),prompt_sha256=hashlib.sha256((SYSTEM+prompt(r)).encode()).hexdigest());atomic(destination,value);return value
 base=dict(question='What was the rate in2011?',draft='The rate in2011 was5%.',target='The rate in2011 was6.5%.')
 for tag,line,expected in [('positive','The rate in2011 was6.5%.',True),('wrong_year','The rate in2009 was6.5%.',False)]:
  r=dict(base,uid=tag,ground_lines=[line]);v=call(r,HERE/'preflight'/(tag+'.json'));assert v['valid'] and v['accepted']==expected,('Evidence-binding preflight failed',tag,v)
 rows=read(HERE/'INPUTS.jsonl')
 with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:list(pool.map(lambda r:call(r,HERE/'labels'/(r['uid']+'.json')),rows))
def report():
 out={};rows=read(HERE/'INPUTS.jsonl')
 for f in ['q3','q35']:
  out[f]={}
  for s in ['prose','figure_or_table']:
   selected=[r for r in rows if r['family']==f and r['stratum']==s];values=[json.loads((HERE/'labels'/(r['uid']+'.json')).read_text()) for r in selected];out[f][s]=dict(cases=len(values),correctable_from_available_evidence=sum(v['accepted'] for v in values),invalid_annotations=sum(not v['valid'] for v in values))
 atomic(HERE/'RESULTS.json',dict(families=out,training_only=True,confirmation_used=False,no_student_quality_improvement_claim=True,interpretation='A positive label is an additional candidate training correction, not proof a 2B editor can learn it. Low support implies a grounding bottleneck rather than just insufficient correction supervision.'))
def workflow():
 from systems.b159_native_refinement_value.workflow import submit
 prepare();j=None
 while j is None:
  j=submit(str(HERE/'frontier/grade.sbatch'),[0])
  if j is None:time.sleep(20)
 atomic(HERE/'JOB.json',dict(job=j))
 while not all((HERE/'labels'/(r['uid']+'.json')).exists() for r in read(HERE/'INPUTS.jsonl')):time.sleep(20)
 report()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report','workflow']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args();globals()[a.phase]()
