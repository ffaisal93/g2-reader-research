"""Metadata-only native training/calibration/test reservation; consumed tests excluded."""
import csv,hashlib,json,re
from collections import defaultdict
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b156_native_source_clean_policy';OLD=ROOT/'experiments/b146_cached_confidence_probe'
def norm(s):
 m=re.search(r'\d{4}\.\d{4,5}',str(s));return m.group() if m else ''
def qnorm(s):return ' '.join(re.findall(r'\w+',s.lower()))
def digest(s):return hashlib.sha256(('b155-native-reserve-v1'+s).encode()).hexdigest()
def answer(a):
 if a.get('unanswerable'):return ''
 v=a.get('free_form_answer') or ('Yes' if a['yes_no'] else 'No') if a.get('yes_no') is not None else a.get('free_form_answer') or '; '.join(a.get('extractive_spans',[]))
 return '' if re.search(r'(?:BIBREF|TABREF|FIGREF)\d+',v or '') else (v or '').strip()
def version(doc,r):
 hits=set(re.findall(re.escape(doc)+r'(v\d+)',json.dumps({k:r.get(k) for k in ['paper_id','arxiv_id','arxiv_url','figures_and_tables','all_figures']},ensure_ascii=False)))
 return doc+next(iter(hits)) if len(hits)==1 else doc

def take(pools,docs,count,cap,usedq):
 out=[];seen=set(usedq);per={d:sorted(pools[d],key=lambda r:digest(r['question'])) for d in docs};chosen=defaultdict(int)
 for round_idx in range(cap):
  for d in docs:
   choices=[r for r in per[d] if qnorm(r['question']) not in seen]
   if choices and chosen[d]<cap:
    r=choices[0];out.append(r);seen.add(qnorm(r['question']));chosen[d]+=1
    if len(out)==count:return out
 return None

def allocate(pools,count,cap,usedq,useddocs,minimal=False):
 docs=sorted((d for d in pools if d not in useddocs),key=digest)
 if minimal:
  result=None
  for n in range(1,len(docs)+1):
   if sum(min(cap,len(pools[d])) for d in docs[:n])<count:continue
   result=take(pools,docs[:n],count,cap,usedq)
   if result is not None:break
 else:result=take(pools,docs,count,cap,usedq)
 assert result is not None,('Insufficient metadata-only source capacity',count,len(docs),sum(min(cap,len(pools[d])) for d in docs))
 useddocs.update(r['document_id'] for r in result);usedq.update(qnorm(r['question']) for r in result);return result

def main():
 assert not (HERE/'RESERVATION.json').exists();ex=json.loads((HERE/'INITIAL_EXCLUSIONS.json').read_text());blocked=set(ex['blocked_document_ids']);usedq=set()
 audit=json.loads((HERE/'SOURCE_SEPARATION_CORRECTION.json').read_text())
 assert audit['qasper_hashed_image_ids_all_resolved'] and set(audit['additional_prior_source_documents'])<=blocked
 usedq.update(qnorm(q) for q in ex.get('additional_training_question_strings',[]))
 for name in ex['source_files']:
  p=Path(name)
  if not p.exists():continue
  if p.suffix=='.csv':rows=csv.DictReader(p.open())
  else:rows=(json.loads(l) for l in p.open() if l.strip())
  for r in rows:usedq.add(qnorm(r.get('question','')))
 usedq.discard('');useddocs=set(blocked);fig=defaultdict(list);prose=defaultdict(list);fitprose=defaultdict(list);seen=set()
 def add(pool,r):
  key=(r['document_id'],qnorm(r['question']))
  if key in seen or key[0] in blocked or key[1] in usedq or not r['reference_answer'].strip():return
  pool[key[0]].append(r);seen.add(key)
 for name in ['SPIQA_testC.json','SPIQA_testB.json']:
  data=json.loads((OLD/'native_spiqa'/name).read_text())
  for doc,r in data.items():
   d=norm(doc) or norm(r.get('arxiv_url',''));pdf=version(d,r)
   if not d or d in blocked:continue
   for i,q in enumerate(r['question']):
    if not (r['Is_figure_in_evidence'][i] or r['Is_table_in_evidence'][i]):continue
    ref=answer(r['answer'][i]) if name=='SPIQA_testC.json' else r['composition'][i].strip()
    add(fig,{'document_id':d,'pdf_identifier':pdf,'question':q,'reference_answer':ref,'dataset':'spiqa_native_testC' if name=='SPIQA_testC.json' else 'spiqa_native_testB_qasa','source_question_key':r['question_key'][i],'stratum':'figure_or_table','reference_origin':'human','public_source':'https://huggingface.co/datasets/google/spiqa'})
 qfiles=[(OLD/'native_qasper/qasper-train-v0.3.json','train'),(OLD/'native_qasper/qasper-dev-v0.3.json','dev'),(HERE/'public_metadata/qasper-test-v0.3.json','test')]
 for path,split in qfiles:
  data=json.loads(path.read_text())
  for doc,r in data.items():
   d=norm(doc)
   if not d or d in blocked:continue
   pdf=version(d,r)
   for qa in r['qas']:
    valid=[v['answer'] for v in qa['answers'] if answer(v['answer'])]
    if not valid:continue
    floats=[a for a in valid if any('FLOAT SELECTED:' in e for e in a.get('evidence',[]))];plain=[a for a in valid if not any('FLOAT SELECTED:' in e for e in a.get('evidence',[]))]
    common={'document_id':d,'pdf_identifier':pdf,'question':qa['question'],'dataset':'qasper_native','source_question_key':qa['question_id'],'reference_origin':'human','public_split':split,'public_source':'https://huggingface.co/datasets/allenai/qasper'}
    if floats:add(fig,{**common,'reference_answer':answer(floats[0]),'stratum':'figure_or_table'})
    elif plain:
     rr={**common,'reference_answer':answer(plain[0]),'stratum':'prose'};add(prose,rr)
     if split in ['train','dev'] and d in prose and any(x['source_question_key']==rr['source_question_key'] for x in prose[d]):fitprose[d].append(rr)
 print(json.dumps({'eligible_human_figure_papers':len(fig),'figure_capacity_cap3':sum(min(3,len(v)) for v in fig.values()),'eligible_human_prose_papers':len(prose),'native_train_prose_papers':len(fitprose)}),flush=True)
 calfig=allocate(fig,64,3,usedq,useddocs,minimal=True);testfig=allocate(fig,100,3,usedq,useddocs)
 testprose=allocate(prose,100,1,usedq,useddocs);calprose=allocate(prose,64,1,usedq,useddocs)
 fitp=allocate(fitprose,256,2,usedq,useddocs,minimal=True)
 train=json.loads((HERE/'public_metadata/SPIQA_train.json').read_text());fitfig=defaultdict(list)
 for doc,r in train.items():
  d=norm(doc) or norm(r.get('paper_id',''))
  if not d or d in useddocs:continue
  pdf=version(d,r)
  for i,qa in enumerate(r['qa']):
   q=qa['question'];ref=qa['answer']
   if isinstance(ref,str) and ref.strip() and qnorm(q) not in usedq:fitfig[d].append({'document_id':d,'pdf_identifier':pdf,'question':q,'reference_answer':ref.strip(),'dataset':'spiqa_native_train','source_question_key':f'{doc}::{i}','stratum':'figure_or_table','reference_origin':'public_dataset_synthetic','public_source':'https://huggingface.co/datasets/google/spiqa','annotation_reference':qa.get('reference')})
 fitv=allocate(fitfig,256,2,usedq,useddocs,minimal=True);split_rows={'fit':fitv+fitp,'calibration':calfig+calprose,'confirmation':testfig+testprose};audit={};allgen=[];allref=[]
 for split,rows in split_rows.items():
  rows=sorted(rows,key=lambda r:digest(split+r['document_id']+r['question']));gen=[];diag=[]
  for r in rows:
   uid='ne2_'+hashlib.sha256((r['dataset']+r['source_question_key']+r['question']).encode()).hexdigest()[:24];v={k:x for k,x in r.items() if k not in ['reference_answer','annotation_reference']};v.update(id=uid,source_group_id=r['document_id'],cascade_split=split);gen.append(v);diag.append({'question_id':uid,'question':r['question'],'reference_answer':r['reference_answer'],'dataset':r['dataset']})
  folder=HERE/'splits'/split;folder.mkdir(parents=True,exist_ok=True)
  for name,values in [('source_questions.jsonl',gen),('diagnostic.jsonl',diag)]: (folder/name).write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in values))
  allgen.extend(gen);allref.extend(diag);audit[split]={'questions':len(rows),'documents':len({r['document_id'] for r in rows}),'figure_or_table':sum(r['stratum']=='figure_or_table' for r in rows),'prose':sum(r['stratum']=='prose' for r in rows),'human_references':sum(r['reference_origin']=='human' for r in rows),'source_questions_sha256':hashlib.sha256((folder/'source_questions.jsonl').read_bytes()).hexdigest()}
 docs={s:{r['document_id'] for r in v} for s,v in split_rows.items()};assert all(not docs[a]&docs[b] for a in docs for b in docs if a!=b);assert not set.union(*docs.values())&blocked;assert len({qnorm(r['question']) for r in allgen})==len(allgen)
 (HERE/'source_questions.jsonl').write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in allgen));(HERE/'diagnostic.jsonl').write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in allref));(HERE/'RESERVATION.json').write_text(json.dumps({'splits':audit,'all_source_documents':len(set.union(*docs.values())),'zero_document_overlap_between_splits_and_known_prior_source_ids':True,'zero_normalized_question_overlap':True,'sampling':'Fixed hash order, per-document caps: FIT2, calibration/test figures3, calibration/test prose1. Every figure/prose split is balanced; multiple questions per figure paper require source-clustered reporting.','training_reference_mix':'Human QASPER prose and public SPIQA synthetic figure QA; calibration and confirmation references human.','new_model_answers_generated_or_inspected':False,'failed_first_confirmation_used_for_training':False,'consumed_confirmation_source_excluded':str(OLD/'native_confirmation/source_questions.jsonl'),'original_arxiv_version_used_when_explicit_in_metadata':True},indent=2)+'\n');print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
