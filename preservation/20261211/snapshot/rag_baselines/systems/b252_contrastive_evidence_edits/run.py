"""FIT-only matched draft interventions, not invented route-outcome labels."""
import argparse,concurrent.futures,hashlib,importlib.util,json,time
from systems.b251_visual_value_critic.data import ROOT,SOURCE,HERE as CRITIC
from systems.b156_native_source_clean_policy.native import read,write,atomic
HERE=ROOT/'experiments/b252_contrastive_evidence_edits'
SYSTEM=('Build a grounded contrastive TRAINING example for a document-QA critic. First verify that the supplied correct draft is fully supported by the actual retrieved pages/text and answers the question. The known training reference is only a check; never treat it as retrieved evidence. If support is missing, return positive_supported:false and edits:[]. Otherwise propose at most two minimal edits that definitely make the answer incorrect or incomplete: swap a visible value/entity/condition with a plausible wrong one, or omit a requested answer item. Each old span must occur exactly once in the draft. Keep the rest unchanged. Avoid stylistic changes, uncertainty phrases and easy nonsense. Return JSON with positive_supported (Boolean), edits (list of objects: old, new, kind in value/entity/condition/omission, source_id identifying an actual image or chunk, quote a short supporting passage or visible label, reason at most15 words). The quote must establish why the ORIGINAL fact is right and the changed answer is wrong or incomplete. If no defensible edit exists, edits may be empty.')
VERIFY=('Validate a contrastive TRAINING pair against only the supplied retrieved evidence. The original draft should correctly and completely answer the question; the edited draft should contain a definite factual/binding error or omit a required answer item. The known training reference is a check, not retrieved evidence. Reject if the original is unsupported, the edited answer remains valid, or the difference is only style. Return JSON: original_supported (Boolean), edited_definitely_wrong_or_incomplete (Boolean), reason at most20 words.')

def prepare():
 source={r['id']:r for r in read(SOURCE/'splits/fit/generation.jsonl')};gold={r['question_id']:r['reference_answer'] for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};seeds=[]
 for fam in ['q3','q35']:
  rows=[r for r in read(CRITIC/'data'/(fam+'.jsonl')) if r['split']=='fit' and all(r['grades']['joint'])]
  for stratum in ['prose','figure_or_table']:
   pool=[r for r in rows if source[r['id']]['stratum']==stratum];chosen=sorted(pool,key=lambda r:hashlib.sha256(('matched-intervention252'+fam+r['id']).encode()).hexdigest())[:16];assert len(chosen)==16
   for r in chosen:
    uid=hashlib.sha256((fam+r['id']+r['draft']).encode()).hexdigest();seeds.append(dict(r,uid=uid,family=fam,stratum=stratum,training_reference=gold[r['id']]))
 write(HERE/'SEEDS.jsonl',seeds);atomic(HERE/'PROTOCOL.json',dict(training_only=True,seeds=64,per_family_per_stratum=16,selection='Fixed hash among FIT drafts graded correct/factual/complete. No CAL or confirmation rows.',hypothesis='Minimal within-question correct/incorrect draft pairs prevent a critic from relying only on question difficulty or model-family priors; train actual evidence binding instead.',generation='Offline27B with actual images/text; deterministic single-span editing; second offline support check. No gold references online.',labels='Auxiliary adequacy only. Do not label whether the real fallback repairs a corruption without running and grading that fallback.',not_yet_used_for_student_training=True))

def content(r,edited=None,images=True):
 from systems.b17_qwen3vl_quote_ablation.core import image_data_url
 from pathlib import Path
 c=[]
 if images:
  for p in r['candidate_pages']:c.extend([dict(type='text',text=p['id']+':'),dict(type='image_url',image_url=dict(url=image_data_url(Path(p['path']),1003520)))])
 text='Question: '+r['question']+'\nOriginal correct draft: '+r['draft']+'\nKnown TRAINING reference (not retrieved evidence): '+r['training_reference']+'\nRetrieved text:\n'+'\n\n'.join(x['chunk_id']+': '+x['text'] for x in r['policy_chunks'])
 if edited is not None:text+='\nEdited draft: '+edited
 c.append(dict(type='text',text=text));return c

def judge():
 spec=importlib.util.spec_from_file_location('grade_base',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 def request(system,user,cap):
  v=mod.post('http://127.0.0.1:8000/v1/chat/completions',dict(model='Qwen3.5-27B',messages=[dict(role='system',content=system),dict(role='user',content=user)],temperature=0,max_tokens=cap,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')));choice=v['choices'][0]
  try:parsed=json.loads(choice['message']['content'])
  except json.JSONDecodeError:parsed=dict(protocol_error=True,raw=choice['message']['content'])
  return parsed,choice['finish_reason'],v.get('usage')
 for tag,question,reference,expected in [('supported','What was Pine revenue in2019?','$42million',True),('wrong_year','What was Pine revenue in2020?','$55million',False)]:
  p=HERE/'preflight'/(tag+'.json')
  if p.exists():v=json.loads(p.read_text())['teacher']
  else:
   r=dict(question=question,draft='Pine revenue was$42million.',training_reference=reference,policy_chunks=[dict(chunk_id='chunk_1',text='In2019 Pine revenue was$42million; Oak revenue was$31million.')]);v,finish,usage=request(SYSTEM,content(r,images=False),512);atomic(p,dict(teacher=v,finish=finish,usage=usage))
  assert v.get('positive_supported')==expected,('Preflight evidence-binding failure',tag,v)
 def one(r):
  dest=HERE/'labels'/(r['uid']+'.json')
  if dest.exists():return
  body=content(r);v,finish,usage=request(SYSTEM,body,512);edits=[];sourceids={x['id'] for x in r['candidate_pages']}|{x['chunk_id'] for x in r['policy_chunks']};valid=isinstance(v.get('positive_supported'),bool) and isinstance(v.get('edits'),list) and finish=='stop'
  if valid and v['positive_supported']:
   for edit in v['edits'][:2]:
    old=edit.get('old');new=edit.get('new');sid=edit.get('source_id');quote=edit.get('quote');kind=edit.get('kind')
    if not isinstance(old,str) or not old or r['draft'].count(old)!=1 or not isinstance(new,str) or old==new or not isinstance(sid,str) or sid not in sourceids or not isinstance(quote,str) or not quote or kind not in ['value','entity','condition','omission']:continue
    if sid in {x['chunk_id'] for x in r['policy_chunks']} and not any(x['chunk_id']==sid and quote in x['text'] for x in r['policy_chunks']):continue
    changed=r['draft'].replace(old,new,1);check,stop,_=request(VERIFY,body+[dict(type='text',text='Edited draft: '+changed)],160);accepted=stop=='stop' and check.get('original_supported') is True and check.get('edited_definitely_wrong_or_incomplete') is True
    edits.append(dict(edit=edit,corrupted_draft=changed,verification=check,accepted=accepted))
  atomic(dest,dict(uid=r['uid'],id=r['id'],family=r['family'],teacher=v,finish=finish,usage=usage,valid=valid,edits=edits,accepted=sum(x['accepted'] for x in edits),training_only=True))
 rows=read(HERE/'SEEDS.jsonl')[a.shard_index::a.num_shards]
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(one,rows))

def report():
 seeds=read(HERE/'SEEDS.jsonl');values=[json.loads((HERE/'labels'/(r['uid']+'.json')).read_text()) for r in seeds];pairs=[]
 for seed,v in zip(seeds,values):
  for i,e in enumerate(v['edits']):
   if e['accepted']:pairs.append(dict(id=seed['uid']+'_'+str(i),source_question_id=seed['id'],source_group_id=seed['source_group_id'],family=seed['family'],question=seed['question'],positive_draft=seed['draft'],negative_draft=e['corrupted_draft'],candidate_pages=seed['candidate_pages'],policy_chunks=seed['policy_chunks'],evidence=e['edit'],auxiliary_label='Original adequate, minimal corruption inadequate; real refinement value not known.'))
 write(HERE/'ACCEPTED_PAIRS.jsonl',pairs);atomic(HERE/'RESULTS.json',dict(training_seeds=len(seeds),teacher_valid=sum(v['valid'] for v in values),accepted_pairs=len(pairs),source_questions=len({r['source_question_id'] for r in pairs}),teacher_cross_check_is_not_independent_human_validation=True,no_student_quality_claim=True,no_evaluation_rows_used=True))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args();globals()[a.phase]()
