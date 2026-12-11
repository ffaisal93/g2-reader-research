import hashlib,json
from systems.b152_repair_coverage.prepare import ROOT,HERE
from systems.b138_state_aware_cascade.canonical import key
from systems.b138_state_aware_cascade.runner import atomic
KEYS=['correct','factually_correct','complete']
def main():
 parents={(r['family'],r['id']):r for r in map(json.loads,(HERE/'parents.jsonl').read_text().splitlines())};refs={r['question_id']:r for r in map(json.loads,(ROOT/'experiments/b140_broad_coverage_controller/data/diagnostic.jsonl').read_text().splitlines())};requests={};mapping={}
 for path in sorted((HERE/'replay').glob('*.json')):
  v=json.loads(path.read_text());r=parents[(v['family'],v['id'])];mapping[path.stem]={}
  for slot,text in [('draft',v['draft']),('full',v['full_answer'])]:
   uid=key(v['id'],text);mapping[path.stem][slot]=uid;requests[uid]={'question_id':uid,'question':r['question'],'reference_answer':refs[r['id']]['reference_answer'],'dataset':refs[r['id']]['dataset']};atomic(HERE/'primary/records'/f'{uid}.json',{'id':uid,'answer':text.strip()})
   dest=HERE/'primary/judgments'/f'anonymous__{uid}.json';dest.parent.mkdir(parents=True,exist_ok=True)
   if not dest.exists():
    for folder in ['b144_primary_aligned_controller/primary/judgments','b146_cached_confidence_probe/primary/judgments']:
     old=ROOT/'experiments'/folder/dest.name
     if old.exists():dest.symlink_to(old);break
 (HERE/'primary/diagnostic.jsonl').write_text(''.join(json.dumps(requests[k],ensure_ascii=False)+'\n' for k in sorted(requests)));atomic(HERE/'primary/MAP.json',mapping);atomic(HERE/'primary/READY.json',{'immutable_requests':len(requests),'training_only':True});print(json.dumps({'replays':len(mapping),'unique_grade_requests':len(requests),'missing':sum(not (HERE/'primary/judgments'/f'anonymous__{k}.json').exists() for k in requests)}),flush=True)
if __name__=='__main__':main()
