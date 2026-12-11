"""Paired selector labels from FIT outputs; inverse action-frequency weights."""
import json,hashlib,time
from pathlib import Path
from systems.b156_native_source_clean_policy.native import read,write,atomic
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b215_balanced_pair_selector';SOURCE=ROOT/'experiments/b156_native_source_clean_policy';BANK=ROOT/'experiments/b194_joint_reuse_value'
KEYS=['correct','factually_correct','complete']
SYSTEM='Choose the candidate that correctly and completely answers the question using the supplied evidence. Both candidates and the visual note may contain mistakes. Preserve the current draft when the refinement has no supported benefit. Reply only A or B.'
def user(row,joint,full,ground,reverse):
 texts=[];seen=set()
 for c in row['policy_chunks']:
  if c['chunk_id'] not in seen:texts.append(c['text'][:450]);seen.add(c['chunk_id'])
 return 'Question: '+row['question'][:1000]+'\nCurrent draft is candidate '+('B' if reverse else 'A')+'.\nCandidate A:\n'+(full if reverse else joint)[:2500]+'\nCandidate B:\n'+(joint if reverse else full)[:2500]+'\nGrounded visual note (may contain errors):\n'+ground[:1500]+'\nRetrieved source passages:\n'+'\n\n'.join(texts[:4])
def main():
 mapping=json.loads((BANK/'teacher/MAP.json').read_text());source={r['id']:r for r in read(SOURCE/'splits/fit/generation.jsonl')};audit={}
 for f in ['q3','q35']:
  records=[];counts=[0,0]
  for p in sorted((BANK/'states/fit'/f).glob('*.json')):
   r=json.loads(p.read_text());j=r['joint_answer'];full=r['reference_answer'].strip() or j
   if j.strip()==full.strip():continue
   grades=[]
   for arm in ['joint','full']:
    uid=mapping['fit::'+f+'::'+arm+'::'+r['id']];g=json.loads((BANK/'teacher/primary'/(uid+'.json')).read_text())['judge'];grades.append(tuple(int(g[k]) for k in KEYS))
   choose=int(grades[1]>grades[0]);counts[choose]+=1;records.append((r,j,full,choose))
  for variant in ['uniform','balanced']:
   rows=[]
   for r,j,full,choose in records:
    weight=len(records)/(2*counts[choose]) if variant=='balanced' else 1.
    for rev in [False,True]:
     target='A' if (choose and rev) or (not choose and not rev) else 'B';rows.append(dict(id=r['id'],source_group_id=r['source_group_id'],prefer_refinement=bool(choose),sample_weight=weight,messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user(source[r['id']],j,full,r['stages']['ground']['answer'],rev)),dict(role='assistant',content=target)]))
   write(HERE/'data'/(f+'_'+variant+'.jsonl'),rows)
  audit[f]=dict(underlying_questions=len(records),prefer_joint=counts[0],prefer_refinement=counts[1],display_orders=2)
 atomic(HERE/'DATA_AUDIT.json',dict(created_unix=time.time(),families=audit,label_rule='Lexicographic strict correctness, factual correctness, completeness; ties keep joint.',weight_rule='N/(2*N_action), computed on FIT only; uniform control uses1.',epoch=1,confirmation_used=False,gold_references_not_in_model_input=True,question_and_pdf_source_splits_disjoint=True))
 print(json.dumps(audit))
if __name__=='__main__':main()
