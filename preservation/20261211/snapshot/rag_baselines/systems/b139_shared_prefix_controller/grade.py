"""Anonymous grading with exact-prompt cache reuse from the preceding pilot."""
import argparse,fcntl,hashlib,json,os
from pathlib import Path
from systems.b138_state_aware_cascade.canonical import key
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b139_shared_prefix_controller';OLD=ROOT/'experiments/b138_state_aware_cascade'
FAMILIES=['q3','q35','gemma4_e4b'];ARMS=['direct','visual','b116_visual','full','b108_priority','fusion']
def main():
 p=argparse.ArgumentParser();p.add_argument('--expected',type=int,required=True);a=p.parse_args()
 base=EXP/'canonical';base.mkdir(exist_ok=True);lock=(base/'PREPARE.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
 if (base/'MANIFEST.json').exists() and json.loads((base/'MANIFEST.json').read_text())['questions']==a.expected:return
 if a.expected==320:assert (EXP/'frozen/READY.json').exists()
 rows=list(map(json.loads,(EXP/'data/questions.jsonl').read_text().splitlines()));rows=[r for r in rows if a.expected==320 or r['cascade_split']!='confirmation'];assert len(rows)==a.expected
 refs={r['question_id']:r for r in map(json.loads,(EXP/'data'/('diagnostic_all.jsonl' if a.expected==320 else 'diagnostic_development.jsonl')).read_text().splitlines())}
 candidates={};routes={};records=base/'records';records.mkdir(exist_ok=True);judgments=base/'judgments';judgments.mkdir(exist_ok=True);cached=0
 def add(r,text):
  nonlocal cached
  uid=key(r['id'],text);candidates[uid]={'question_id':uid,'question':r['question'],'reference_answer':refs[r['id']]['reference_answer'],'dataset':r['dataset']};dest=records/(uid+'.json')
  if not dest.exists():dest.write_text(json.dumps({'id':uid,'answer':text.strip(),'source_question_id':r['id']},ensure_ascii=False)+'\n')
  prev=OLD/'canonical/judgments'/('anonymous__'+uid+'.json');dest=judgments/prev.name
  if prev.exists() and not dest.exists():dest.symlink_to(prev);cached+=1
  return uid
 for family in FAMILIES:
  routes[family]={arm:[] for arm in ARMS}
  for r in rows:
   v=json.loads((EXP/'evaluation'/family/'records'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text())
   for arm in ARMS:routes[family][arm].append(add(r,v['answers'][arm]))
 if a.expected==320:
  lookup={r['id']:r for r in rows}
  for family in FAMILIES:
   files=list((EXP/'timing'/family).glob('*.json'));assert len(files)==96,(family,len(files))
   for f in files:
    v=json.loads(f.read_text())
    for mode in ['always_reference','always_selected','cascade']:add(lookup[v['id']],v[mode]['answer'])
 (base/'diagnostic.jsonl').write_text(''.join(json.dumps(candidates[k],ensure_ascii=False)+'\n' for k in sorted(candidates)))
 value={'questions':a.expected,'requests':sorted(candidates),'routes':routes,'newly_reused_exact_prompt_grades':cached,'anonymous_model_and_route':True}
 temp=base/'MANIFEST.tmp';temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(base/'MANIFEST.json');print(json.dumps({'questions':a.expected,'unique_candidates':len(candidates),'cache_reused':cached}))
if __name__=='__main__':main()
