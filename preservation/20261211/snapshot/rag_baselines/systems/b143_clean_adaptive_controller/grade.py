"""Primary frozen-rubric scoring, reusing only exact question/answer cache hits."""
import argparse,hashlib,json
from pathlib import Path
from systems.b138_state_aware_cascade.canonical import key
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b143_clean_adaptive_controller';OLD=ROOT/'experiments/b139_shared_prefix_controller';MODES=['always_reference','early_only','adaptive','direct_512'];FAMILIES=['q3','q35','gemma4_e4b']
def main():
 global EXP
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--root');a=p.parse_args();assert a.prepare
 if a.root:EXP=Path(a.root)
 rows=list(map(json.loads,(OLD/'natural_transfer/generation.jsonl').read_text().splitlines()));blocked=set(json.loads((EXP/'DATA_EXCLUSIONS.json').read_text())['excluded_transfer_ids']);rows=[r for r in rows if r['id'] not in blocked];refs={r['question_id']:r for r in map(json.loads,(OLD/'natural_transfer/diagnostic.jsonl').read_text().splitlines())};base=EXP/'confirmation/canonical';(base/'records').mkdir(parents=True,exist_ok=True);(base/'judgments').mkdir(exist_ok=True);jobs={}
 def add(qid,text):
  uid=key(qid,text);jobs[uid]={'question_id':uid,'question':refs[qid]['question'],'reference_answer':refs[qid]['reference_answer'],'dataset':refs[qid]['dataset']};(base/'records'/(uid+'.json')).write_text(json.dumps({'id':uid,'answer':text.strip()})+'\n');dest=base/'judgments'/('anonymous__'+uid+'.json');prior=OLD/'natural_transfer/canonical/judgments'/dest.name
  if prior.exists() and not dest.exists():dest.symlink_to(prior)
 for f in FAMILIES:
  files=list((EXP/'confirmation/timing'/f).glob('*.json'));assert len(files)==len(rows),(f,len(files))
  for p in files:
   v=json.loads(p.read_text())
   for mode in MODES:add(v['id'],v[mode]['answer'])
   add(v['id'],v['always_reference']['first_answer'])
   static=json.loads((EXP/'confirmation/static'/f/p.name).read_text());add(v['id'],static['answer'])
 (base/'diagnostic.jsonl').write_text(''.join(json.dumps(jobs[k],ensure_ascii=False)+'\n' for k in sorted(jobs)));missing=[k for k in jobs if not (base/'judgments'/('anonymous__'+k+'.json')).exists()];(base/'MANIFEST.json').write_text(json.dumps({'questions':len(rows),'requests':sorted(jobs),'missing':missing,'anonymous':True,'cached_exact_questions_and_answers':len(jobs)-len(missing)},indent=2)+'\n');print(json.dumps({'requests':len(jobs),'missing':len(missing)}))
if __name__=='__main__':main()
