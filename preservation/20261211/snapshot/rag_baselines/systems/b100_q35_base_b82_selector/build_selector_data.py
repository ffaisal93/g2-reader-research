#!/usr/bin/env python3
import json,random,argparse,collections
from pathlib import Path
SYSTEM="""You select the better answer to a document question. Compare every requested answer part.
The B82 evidence note is untrusted and may be incomplete or wrong. Prefer the candidate that is
factually correct, complete, directly responsive, and concise. Return exactly A or B."""
def load_dir(p,key='id'):
 d={}
 for f in p.glob('*.json'):
  r=json.load(open(f));d[r.get(key) or r.get('question_id')]=r
 return d
def messages(r,preferred,swap):
 cand=[('base',r['base_answer']),('b82',r['b82_answer'])]
 if swap:cand.reverse()
 target=None; blocks=[]
 for letter,(name,answer) in zip('AB',cand):
  blocks.append(f'CANDIDATE {letter} ({name}):\n{answer}')
  if name==preferred:target=letter
 user=f"QUESTION:\n{r['question']}\n\n"+'\n\n'.join(blocks)+f"\n\nUNTRUSTED B82 EVIDENCE:\n{r.get('evidence','')}\n\nB82 LOCATION NOTE:\n{r.get('locate','')}\n\nWhich candidate is better? Return exactly A or B."
 return [{'role':'system','content':SYSTEM},{'role':'user','content':user},{'role':'assistant','content':target}]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--experiment',type=Path,required=True);ap.add_argument('--seed',type=int,default=10035);a=ap.parse_args();e=a.experiment
 pairs=load_dir(e/'training/pairs'); jb=load_dir(e/'evaluation/judgments/train_base','question_id'); jt=load_dir(e/'evaluation/judgments/train_b82','question_id')
 ids=set(pairs)&set(jb)&set(jt)
 if len(ids)!=1500:raise RuntimeError({'aligned':len(ids)})
 base=[]; counts=collections.Counter()
 for q in ids:
  r=pairs[q];bc=bool(jb[q]['judge']['correct']);tc=bool(jt[q]['judge']['correct'])
  outcome='both_correct' if bc and tc else 'base_only' if bc else 'b82_only' if tc else 'both_wrong'
  preferred='b82' if outcome=='b82_only' else 'base';counts[outcome]+=1
  base.append({'id':q,'group':str(r.get('document_id') or q),'outcome':outcome,'base_correct':bc,'b82_correct':tc,'preferred_route':preferred,'row':r})
 groups=list({x['group'] for x in base});random.Random(a.seed).shuffle(groups); target=300; chosen=set();n=0
 by=collections.Counter(x['group'] for x in base)
 for g in groups:
  if n>=target:break
  chosen.add(g);n+=by[g]
 tr=[x for x in base if x['group'] not in chosen];va=[x for x in base if x['group'] in chosen]
 (e/'selector/data').mkdir(parents=True,exist_ok=True)
 with open(e/'selector/data/train.jsonl','w') as h:
  for x in tr:
   reps=5 if x['outcome'] in {'base_only','b82_only'} else 1
   for k in range(reps):
    for swap in (False,True):
     z={'id':f"{x['id']}__{k}_{int(swap)}",'source_id':x['id'],'group':x['group'],'swap':swap,'preferred_route':x['preferred_route'],'label_source':x['outcome'],'messages':messages(x['row'],x['preferred_route'],swap)}
     h.write(json.dumps(z,ensure_ascii=False)+'\n')
 with open(e/'selector/data/validation.jsonl','w') as h:
  for x in va:
   z={'id':x['id'],'group':x['group'],'swap':False,'preferred_route':x['preferred_route'],'label_source':x['outcome'],'base_correct':x['base_correct'],'b82_correct':x['b82_correct'],'messages':messages(x['row'],x['preferred_route'],False)}
   h.write(json.dumps(z,ensure_ascii=False)+'\n')
 manifest={'status':'PASS','records':len(base),'outcomes':dict(counts),'train_questions':len(tr),'validation_questions':len(va),'train_augmented':sum(10 if x['outcome'] in {'base_only','b82_only'} else 2 for x in tr),'document_overlap':len({x['group'] for x in tr}&{x['group'] for x in va}),'evaluation_used':False}
 (e/'selector/data/MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
