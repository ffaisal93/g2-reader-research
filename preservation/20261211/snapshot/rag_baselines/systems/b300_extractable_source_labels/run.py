"""Rejudge invalid FIT annotations using extractive sentence-ID citations.

The original source judgments remain immutable. No old label or invalidity
reason enters the teacher prompt. IDs map back to exact original substrings;
then the existing literal-span validator is applied to the projected response.
"""
import argparse,concurrent.futures,hashlib,importlib.util,json,os,re,time
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b269_teacher_correction_coverage.source_validation import candidate_validity
HERE=ROOT/'experiments/b300_extractable_source_labels';OLD=ROOT/'experiments/b296_actual_expert_training'
SYSTEM='Grade anonymized document-QA TRAINING candidates using the actual retrieved images and passages. Check every assertion and every requested part; bind values to their entity, row, column, panel, unit, date and condition. The known reference is check-only and can be wrong: precise source bindings take priority over it. Judge candidates independently. Candidate sentences have IDs solely for locating an error; do not assume any sentence is wrong. Return JSON candidates:list, each with id, label_valid:Boolean (can these sources confidently establish the judgment?), correct:Boolean, factually_correct:Boolean, complete:Boolean, errors:list of at most1 object with sentence_id (an actual sentence ID of this candidate containing the error) and source_id (an actual supplied image/chunk exposing it). correct:true requires factually_correct:true and complete:true. Completeness checks coverage of all requested parts separately from factual accuracy. For factual negatives with label_valid:true, cite the sentence containing the false claim and its source. For factual positives use errors:[]. Use label_valid:false when unreadable or unresolved. No explanations or rewritten quotations.'

def module():
 spec=importlib.util.spec_from_file_location('sentence_source_teacher',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def content(r):
 # Same original bitmap helper and source rendering as B263, without importing
 # unrelated historical Torch training/entailment modules into a CPU API client.
 from pathlib import Path
 from systems.b17_qwen3vl_quote_ablation.core import image_data_url
 c=[]
 for p in r['candidate_pages']:c.extend([dict(type='text',text=p['id']+':'),dict(type='image_url',image_url=dict(url=image_data_url(Path(p['path']),1003520)))])
 text='Question: '+r['question']+'\nKnown TRAINING reference (check only): '+r['reference']+'\nRetrieved text:\n'+'\n\n'.join(x['chunk_id']+': '+x['text'] for x in r['policy_chunks'])+'\nAnonymous candidates:\n'+'\n\n'.join(v['id']+': '+v['text'] for v in r['candidates']);c.append(dict(type='text',text=text));return c

def units(text,cid):
 out=[];start=0
 for match in list(re.finditer(r'(?<=[.!?])\s+|\n+',text))+[None]:
  end=match.start() if match else len(text);part=text[start:end];left=len(part)-len(part.lstrip());right=len(part.rstrip());a=start+left;b=start+right
  if b>a:out.append(dict(id=cid+'_s'+str(len(out)+1),start=a,end=b,text=text[a:b]))
  if match:start=match.end()
 return out

def finalize(r):
 r=dict(r);r['sentences']={c['id']:units(c['text'],c['id']) for c in r['candidates']};assert all(r['sentences'].values());clean={k:r[k] for k in ['question','reference','candidate_pages','policy_chunks','candidates','sentences']};r['uid']=hashlib.sha256(json.dumps([SYSTEM,clean],sort_keys=True).encode()).hexdigest();return r

def prepare():
 oldinputs={r['uid']:r for r in read(OLD/'teacher/source_inputs.jsonl')};mapping=json.loads((OLD/'teacher/SOURCE_MAP.json').read_text());blocked=set(json.loads((OLD/'teacher/WITHHELD_QUESTIONS.json').read_text())['ids']);requests={};links=[]
 for key,m in mapping.items():
  family,qid=key.split('::',1)
  if qid in blocked:continue
  p=OLD/'teacher/source'/(m['uid']+'.json');v=json.loads(p.read_text());r=oldinputs[m['uid']]
  for candidate in r['candidates']:
   cid=candidate['id']
   if v['annotation_validity'].get(cid):continue
   row={k:r[k] for k in ['id','question','reference','candidate_pages','policy_chunks']};row['candidates']=[dict(id='A',text=candidate['text'])];row=finalize(row);requests[row['uid']]=row
   links.append(dict(family=family,id=qid,old_uid=m['uid'],old_candidate_id=cid,new_uid=row['uid'],new_candidate_id='A',arms=[a for a,c in m['arms'].items() if c==cid]))
 write(HERE/'INPUTS.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(HERE/'LINKS.jsonl',links);fixtures=[]
 for r in read(OLD/'teacher/SOURCE_PREFLIGHT.jsonl'):fixtures.append(finalize({k:v for k,v in r.items() if k not in ['uid','sentences']}))
 write(HERE/'PREFLIGHT.jsonl',fixtures);atomic(HERE/'PROTOCOL.json',dict(unique_requests=len(requests),old_group_candidate_links=len(links),fit_only=True,no_new_questions=True,no_held_source_labels=True,only_old_invalid_annotations_rejudged=True,old_valid_labels_unchanged=True,old_labels_and_invalidity_reason_absent_from_prompt=True,no_automatic_negative_label=True,exact_original_sentence_substrings_projected_then_original_validator_applied=True,max_tokens=512,mandatory_adversarial_reference_preflight=True,no_online_teacher_or_format_change=True,teacher_not_human_gold=True));print(json.dumps(dict(requests=len(requests),links=len(links))))

def request(m,endpoint,r):
 shown=dict(r,candidates=[dict(id=c['id'],text='\n'.join(s['id']+': '+s['text'] for s in r['sentences'][c['id']])) for c in r['candidates']]);payload=m.post(endpoint,dict(model='Qwen3.5-27B',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=content(shown))],temperature=0,max_tokens=512,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')));choice=payload['choices'][0];raw=choice['message']['content']
 try:parsed=json.loads(raw)
 except (TypeError,json.JSONDecodeError):parsed={}
 if not isinstance(parsed,dict):parsed={}
 projected=json.loads(json.dumps(parsed));lookup={c['id']:{s['id']:s for s in r['sentences'][c['id']]} for c in r['candidates']};labels=projected.get('candidates',[]) if isinstance(projected,dict) else []
 for label in labels if isinstance(labels,list) else []:
  if not isinstance(label,dict):continue
  if not isinstance(label.get('errors'),list):continue
  mapped=[]
  for e in label.get('errors',[]) if isinstance(label.get('errors'),list) else []:
   if not isinstance(e,dict):continue
   s=lookup.get(label.get('id'),{}).get(e.get('sentence_id'))
   if s:mapped.append(dict(span=s['text'],source_id=e.get('source_id'),sentence_id=s['id'],start=s['start'],end=s['end']))
  label['errors']=mapped
 valid=candidate_validity(projected,choice['finish_reason'],r['candidates'],{p['id'] for p in r['candidate_pages']}|{c['chunk_id'] for c in r['policy_chunks']})
 for label in labels if isinstance(labels,list) else []:
  if isinstance(label,dict) and label.get('id') in valid and label.get('correct') and (label.get('factually_correct') is not True or label.get('complete') is not True):valid[label['id']]=False
 return dict(uid=r['uid'],raw=raw,original_teacher=parsed,teacher=projected,annotation_validity=valid,finish_reason=choice['finish_reason'],usage=payload.get('usage'),sentence_spans_are_exact_candidate_substrings=True,teacher_not_human_gold=True)

def pipeline(a):
 m=module();ok=True;fixture=read(HERE/'PREFLIGHT.jsonl');system_sha=hashlib.sha256(SYSTEM.encode()).hexdigest()
 for r in fixture:
  v=request(m,a.endpoint,r);values=v['teacher'].get('candidates',[]);labels={x['id']:x for x in values if isinstance(x,dict) and 'id' in x} if isinstance(values,list) else {};good=all(v['annotation_validity'].get(cid) and labels.get(cid,{}).get('label_valid') is True and labels[cid].get('correct') is expected and labels[cid].get('factually_correct') is expected for cid,expected in r['expected'].items());v['passed']=bool(good);ok=ok and good;atomic(HERE/'preflight'/str(a.shard_index)/(r['uid']+'.json'),v)
 atomic(HERE/'preflight'/(str(a.shard_index)+'.json'),dict(passed=bool(ok),system_sha256=system_sha,fixture_sha256=hashlib.sha256((HERE/'PREFLIGHT.jsonl').read_bytes()).hexdigest(),teacher_not_human_gold=True));assert ok,'New extractive-ID source auditor failed preflight; stop and inspect.'
 rows=[r for r in read(HERE/'INPUTS.jsonl') if int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%a.num_shards==a.shard_index]
 def one(r):
  p=HERE/'labels'/(r['uid']+'.json')
  if p.exists() or time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-75:return
  atomic(p,request(m,a.endpoint,r))
 with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:list(pool.map(one,rows))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','pipeline']);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();prepare() if a.phase=='prepare' else pipeline(a)
