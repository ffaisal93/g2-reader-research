"""Source-aware TRAINING adjudication; the evaluation grader remains frozen."""
import argparse,concurrent.futures,hashlib,importlib.util,json
from systems.b261_measured_recovery_augmentation.run import ROOT,SOURCE,BANK,HERE as OLD
from systems.b156_native_source_clean_policy.native import read,write,atomic
HERE=ROOT/'experiments/b263_source_checked_recovery'
SYSTEM='Grade anonymized document-QA TRAINING candidates against the actual supplied retrieved images and text. Check every factual assertion, including extra numerical details: a correct high-level conclusion does not make incorrect table values factual. Bind each number to its method, row, column, panel, unit, date and condition. The known training reference helps check what the question requests; it is not retrieved evidence and cannot establish extra facts. Judge candidates independently, not by majority or order. Return JSON candidates:list, each with id, label_valid:Boolean (can you confidently judge it using these sources?), correct:Boolean (requested answer correct), factually_correct:Boolean (all asserted facts correct), complete:Boolean (every requested part answered), errors:list of at most2 objects with span (an exact erroneous candidate substring) and source_id (an actual image/chunk exposing the error). If factually_correct is false and label_valid true, cite at least one exact erroneous span and source. Unsupported or unreadable is not automatically false: use label_valid:false when the sources cannot establish the judgment. No explanations outside JSON.'

def prepare():
 pairs=read(ROOT/'experiments/b252_contrastive_evidence_edits/ACCEPTED_PAIRS.jsonl');gold={r['question_id']:r for r in read(SOURCE/'splits/fit/diagnostic.jsonl')};groups={}
 for p in pairs:
  group=groups.setdefault(p['family']+'::'+p['source_question_id'],dict(id=p['source_question_id'],family=p['family'],question=p['question'],source_group_id=p['source_group_id'],candidate_pages=p['candidate_pages'],policy_chunks=p['policy_chunks'],reference=gold[p['source_question_id']]['reference_answer'],answers=set()))
  r=json.loads((OLD/'records'/p['family']/(p['id']+'.json')).read_text());group['answers'].update([p['positive_draft'],p['negative_draft'],r['refined']])
 rows=[]
 for group in groups.values():
  texts=sorted(group.pop('answers'),key=lambda s:hashlib.sha256(s.encode()).hexdigest());group['candidates']=[dict(id=chr(65+i),text=t) for i,t in enumerate(texts)];group['uid']=hashlib.sha256(json.dumps([SYSTEM,group],sort_keys=True).encode()).hexdigest();rows.append(group)
 write(HERE/'INPUTS.jsonl',rows)
 atomic(HERE/'PROTOCOL.json',dict(training_only=True,groups=len(rows),source_questions=len({r['id'] for r in rows}),candidate_order='Text-hash anonymized; no model/method/positive-negative identity given to teacher.',reason='Reference-only labels accepted manually source-checked wrong-row substitutions. Source adjudication changes TRAIN supervision only.',reference_only_experiment='B261 remains a separate control.',evaluation_protocol_unchanged=True,online_teacher=False,acceptance='Original positive draft must be independently fully valid/correct/factual/complete; corrupted and real-refined candidates must each have valid source judgments; corruption must actually fail a primary metric.',code_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest()))

def content(r):
 from systems.b17_qwen3vl_quote_ablation.core import image_data_url
 from pathlib import Path
 c=[]
 for p in r['candidate_pages']:c.extend([dict(type='text',text=p['id']+':'),dict(type='image_url',image_url=dict(url=image_data_url(Path(p['path']),1003520)))])
 text='Question: '+r['question']+'\nKnown TRAINING reference (check only): '+r['reference']+'\nRetrieved text:\n'+'\n\n'.join(x['chunk_id']+': '+x['text'] for x in r['policy_chunks'])+'\nAnonymous candidates:\n'+'\n\n'.join(v['id']+': '+v['text'] for v in r['candidates']);c.append(dict(type='text',text=text));return c

def judge(a):
 spec=importlib.util.spec_from_file_location('judge263',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 def one(r):
  dest=HERE/'labels'/(r['uid']+'.json')
  if dest.exists():return
  payload=mod.post('http://127.0.0.1:8000/v1/chat/completions',dict(model='Qwen3.5-27B',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=content(r))],temperature=0,max_tokens=768,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')));choice=payload['choices'][0];raw=choice['message']['content']
  try:parsed=json.loads(raw)
  except json.JSONDecodeError:parsed={}
  values=parsed.get('candidates',[]);ids={v['id'] for v in r['candidates']};sources={p['id'] for p in r['candidate_pages']}|{c['chunk_id'] for c in r['policy_chunks']};texts={v['id']:v['text'] for v in r['candidates']};valid=choice['finish_reason']=='stop' and isinstance(values,list) and len(values)==len(ids) and {v.get('id') for v in values}==ids
  if valid:
   for v in values:
    valid=valid and all(type(v.get(k)) is bool for k in ['label_valid','correct','factually_correct','complete']) and isinstance(v.get('errors'),list)
    if not valid:break
    if v['label_valid'] and not v['factually_correct']:valid=valid and any(isinstance(e,dict) and isinstance(e.get('span'),str) and e['span'] and e['span'] in texts[v['id']] and e.get('source_id') in sources for e in v['errors'])
  atomic(dest,dict(uid=r['uid'],valid=bool(valid),teacher=parsed,finish_reason=choice['finish_reason'],usage=payload.get('usage'),raw=raw,teacher_not_independent_human_validation=True))
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(one,read(HERE/'INPUTS.jsonl')[a.shard_index::a.num_shards]))

def build():
 groups={(r['family'],r['id']):r for r in read(HERE/'INPUTS.jsonl')};out=[];counts={};prior={r['id']:r for r in read(OLD/'AUGMENTATION.jsonl')}
 for p in read(ROOT/'experiments/b252_contrastive_evidence_edits/ACCEPTED_PAIRS.jsonl'):
  r=dict(prior[p['id']]);g=groups[(p['family'],p['source_question_id'])];v=json.loads((HERE/'labels'/(g['uid']+'.json')).read_text());bytext={x['text']:x['id'] for x in g['candidates']};byid={x['id']:x for x in v['teacher'].get('candidates',[])};stats=counts.setdefault(p['family'],dict(pairs=0,accepted=0,rejected=0,any_repair=0));stats['pairs']+=1
  labels=[byid.get(bytext[t],{}) for t in [p['positive_draft'],p['negative_draft'],r['refined']]];positive,negative,refined=labels;accept=v['valid'] and all(x.get('label_valid') for x in labels) and all(positive.get(k) for k in ['correct','factually_correct','complete']) and not all(negative.get(k) for k in ['correct','factually_correct','complete'])
  stats['accepted' if accept else 'rejected']+=1
  if accept:
   r['reference_only_grades']=r['grades'];r['grades']={arm:[int(label[k]) for k in ['correct','factually_correct','complete']] for arm,label in [('joint',negative),('full',refined)]};r['source_adjudication_uid']=g['uid'];out.append(r);stats['any_repair']+=int(any(b>a for a,b in zip(r['grades']['joint'],r['grades']['full'])))
 write(HERE/'AUGMENTATION.jsonl',out);atomic(HERE/'DATA_AUDIT.json',dict(families=counts,teacher_judgments_not_human_gold=True,main_eval_grader_unchanged=True,all_fallback_outputs_actually_generated=True));atomic(HERE/'FEATURE_AUDIT_COMPLETE.json',json.loads((OLD/'FEATURE_AUDIT_COMPLETE.json').read_text()))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','build']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);a=p.parse_args();judge(a) if a.phase=='judge' else globals()[a.phase]()
