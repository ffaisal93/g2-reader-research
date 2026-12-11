"""Label-free multi-view inputs for late policy selection and early escalation."""
import hashlib,json,re
from pathlib import Path
from systems.b137_adaptive_solver_pilot.run import ROOT,EXP,POLICIES
FAMILIES=['q3','q35','gemma4_e4b'];ARMS=list(POLICIES)
def load_rows():return [json.loads(l) for l in (EXP/'data/questions.jsonl').open()]
def prepare():
 views=[]
 for f in FAMILIES:
  for r in load_rows():
   stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';state=json.loads((EXP/'evaluation'/f/'stages'/stem).read_text())
   for name,key in [('question',None),('draft','direct'),('visual','visual_evidence'),('text','text_evidence')]+[(a,a) for a in ARMS]:
    v=r['question'] if key is None else state[key]
    views.append({'id':f+'::'+r['id']+'::'+name,'question':v,'family':f,'question_id':r['id'],'view':name})
 (EXP/'data/embedding_inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in views));print('Label-free embedding views:',len(views),flush=True)
if __name__=='__main__':prepare()
