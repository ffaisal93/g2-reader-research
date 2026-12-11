"""Reserve audited original questions using source metadata only, before any inference.

Strict transfer excludes every previously supplied image, including distractors.
Insufficient domains are reported rather than silently relaxing that exclusion.
"""
import concurrent.futures,hashlib,json,re
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b139_shared_prefix_controller'
def norm(v):
 v=str(v).lower().replace('https://','http://');m=re.search(r'\d{4}\.\d{4,5}',v)
 return m.group(0) if m else v.rstrip('/')
def qnorm(v):return ' '.join(re.findall(r'\w+',v.lower()))
def main():
 dest=EXP/'natural_transfer';dest.mkdir(exist_ok=True)
 if (dest/'RESERVATION.json').exists():return
 source=list(map(json.loads,(ROOT/'sft_1000_v2/manifest.jsonl').read_text().splitlines()));accepted={}
 for split in ['train','validation']:
  for line in (ROOT/f'b75_qwen3vl32b_evidence_teacher_v1/sft_final_audited/{split}.jsonl').open():
   r=json.loads(line);accepted[r['family_id']]=[c['image'] for m in r['messages'] if m['role']=='user' for c in m['content'] if c['type']=='image']
 old=list(map(json.loads,(EXP/'data/questions.jsonl').read_text().splitlines()));old_docs={norm(r['document_id']) for r in old};old_hash={p['sha256'] for r in old for p in r['candidate_pages']};old_q={qnorm(r['question']) for r in old}
 rows=[];mismatches=[]
 for r in source:
  paths=accepted.get(r['family_id'])
  if not paths:continue
  if [Path(p).name for p in paths]!=[Path(p).name for p in r['image_paths']]:mismatches.append(r['family_id']);continue
  if norm(r['document_id']) in old_docs or qnorm(r['question']) in old_q:continue
  rows.append({**r,'image_paths':paths})
 paths=sorted({p for r in rows for p in r['image_paths']})
 def digest(path):return path,hashlib.sha256(Path(path).read_bytes()).hexdigest()
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:hashes=dict(pool.map(digest,paths))
 selected=[];availability={};excluded={};seen=set()
 for domain in sorted({r['dataset'] for r in rows}):
  candidates=[];excluded[domain]=0
  for r in rows:
   if r['dataset']!=domain:continue
   if any(hashes[p] in old_hash for p in r['image_paths']):excluded[domain]+=1;continue
   candidates.append(r)
  availability[domain]=len(candidates)
  for r in sorted(candidates,key=lambda r:hashlib.sha256(('b139-natural-reserve-v1'+r['family_id']).encode()).hexdigest()):
   doc=norm(r['document_id'])
   if doc in seen:continue
   selected.append(r);seen.add(doc)
   if sum(v['dataset']==domain for v in selected)>=20:break
 generation=[];diagnostic=[]
 for r in selected:
  uid='natural_'+hashlib.sha256(r['family_id'].encode()).hexdigest()[:24]
  generation.append({'id':uid,'question':r['question'],'dataset':r['dataset'],'document_id':r['document_id'],'source_group_id':norm(r['document_id']),'candidate_pages':[{'id':f'image_{i+1}','path':p,'sha256':hashes[p]} for i,p in enumerate(r['image_paths'])]})
  diagnostic.append({'question_id':uid,'question':r['question'],'dataset':r['dataset'],'reference_answer':r['answer'],'family_id':r['family_id']})
 for name,values in [('generation.jsonl',generation),('diagnostic.jsonl',diagnostic)]:
  (dest/name).write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in values))
 audit={'policy_frozen_before_reservation':(EXP/'frozen/READY.json').exists(),'predictions_generated':False,'selection_uses_outcomes':False,'source':'audited accepted original-style training questions; not official held-out benchmark','desired_per_domain':20,'strict_eligible_records':availability,'excluded_prior_image_exposure':excluded,'selected_per_domain':{d:sum(r['dataset']==d for r in selected) for d in availability},'audit_image_order_mismatch_excluded':mismatches,'image_disjointness_scope':'all five candidate images against all B139 supplied images, including distractors','question_hash':hashlib.sha256((dest/'generation.jsonl').read_bytes()).hexdigest(),'corpus_extension_required_before_inference':True}
 (dest/'RESERVATION.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
