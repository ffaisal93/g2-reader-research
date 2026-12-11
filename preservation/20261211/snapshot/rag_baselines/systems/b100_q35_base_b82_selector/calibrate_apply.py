#!/usr/bin/env python3
import json,glob,argparse,hashlib
from pathlib import Path
def ldjsons(p,key='id'):
 d={}
 for f in p.glob('*.json'):
  r=json.load(open(f));d[r.get(key) or r['question_id']]=r
 return d
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--experiment',type=Path,required=True);ap.add_argument('--b99',type=Path,required=True);a=ap.parse_args();e=a.experiment
 va={r['id']:r for r in map(json.loads,open(e/'selector/data/validation.jsonl'))};vp=ldjsons(e/'selector/validation_predictions')
 if set(va)!=set(vp):raise RuntimeError((len(va),len(vp)))
 cand=sorted({0.,1.,*[x['probability_planned'] for x in vp.values()]});best=None
 for th in cand:
  correct=sum((r['b82_correct'] if vp[q]['probability_planned']>=th else r['base_correct']) for q,r in va.items());switch=sum(vp[q]['probability_planned']>=th for q in va)
  score=(correct,-switch)
  if best is None or score>best[0]:best=(score,th)
 (_,neg),th=best
 ep=ldjsons(e/'selector/eval_predictions');jb=ldjsons(a.b99/'evaluation/judgments/q35_base','question_id');jt=ldjsons(a.b99/'evaluation/judgments/q35_trained_b82','question_id')
 ids=set(ep)&set(jb)&set(jt)
 metrics={};switches=sum(ep[q]['probability_b82']>=th for q in ids)
 for k in ['correct','factually_correct','complete']:
  n=sum((jt[q]['judge'][k] if ep[q]['probability_b82']>=th else jb[q]['judge'][k]) for q in ids);metrics[k]={'count':n,'rate':n/len(ids)}
 report={'status':'PASS','evaluation_outcomes_used_for_training_or_threshold':False,'validation_records':len(va),'validation_correct':best[0][0],'validation_switches':-best[0][1],'threshold':th,'evaluation_records':len(ids),'b82_routes':switches,'metrics':metrics,'base_strict':sum(jb[q]['judge']['correct'] for q in ids)/len(ids),'b82_strict':sum(jt[q]['judge']['correct'] for q in ids)/len(ids),'oracle_strict':sum(jb[q]['judge']['correct'] or jt[q]['judge']['correct'] for q in ids)/len(ids)}
 raw=json.dumps(report,sort_keys=True).encode();report['sha256']=hashlib.sha256(raw).hexdigest();(e/'RESULTS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
