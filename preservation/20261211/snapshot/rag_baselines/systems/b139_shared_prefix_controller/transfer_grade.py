"""Blind, exact-answer-deduplicated transfer scoring; never updates the controller."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from systems.b138_state_aware_cascade.canonical import key
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b139_shared_prefix_controller/natural_transfer';FAMILIES=['q3','q35','gemma4_e4b'];MODES=['always_reference','cascade','direct_512','first_reader'];KEYS=['correct','factually_correct','complete']
def data():
 from systems.b104_visdom_reader.run_visdom import extract_sections
 rows=list(map(json.loads,(EXP/'generation.jsonl').read_text().splitlines()));out={}
 for f in FAMILIES:
  out[f]={}
  for r in rows:
   v=json.loads((EXP/'timing'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text());raw=v['always_reference']['trace'][0]['answer'];prefix=v['always_reference']['prefix'];v['first_reader']={'answer':extract_sections(raw)['Answer'] if prefix=='visual' else raw}
   out[f][r['id']]=v
 return rows,out
def prepare():
 rows,out=data();refs={r['question_id']:r for r in map(json.loads,(EXP/'diagnostic.jsonl').read_text().splitlines())};base=EXP/'canonical';(base/'records').mkdir(parents=True,exist_ok=True);(base/'judgments').mkdir(exist_ok=True);requests={}
 for f in FAMILIES:
  for r in rows:
   for mode in MODES:
    text=out[f][r['id']][mode]['answer'];uid=key(r['id'],text);requests[uid]={'question_id':uid,'question':r['question'],'reference_answer':refs[r['id']]['reference_answer'],'dataset':r['dataset']};(base/'records'/(uid+'.json')).write_text(json.dumps({'id':uid,'answer':text.strip()})+'\n')
 (base/'diagnostic.jsonl').write_text(''.join(json.dumps(requests[k],ensure_ascii=False)+'\n' for k in sorted(requests)));(base/'MANIFEST.json').write_text(json.dumps({'questions':len(rows),'requests':sorted(requests),'policy_retraining_allowed':False},indent=2)+'\n');print('Unique transfer judgments:',len(requests))
def report():
 from systems.b138_state_aware_cascade.report import paired_interval
 rows,out=data();result={}
 for f in FAMILIES:
  scores={}
  for mode in MODES:
   a=[]
   for r in rows:
    text=out[f][r['id']][mode]['answer'];v=json.loads((EXP/'canonical/judgments'/('anonymous__'+key(r['id'],text)+'.json')).read_text())['judge'];a.append([float(v[k]) if text.strip() else 0. for k in KEYS])
   scores[mode]=np.asarray(a)
  delta=scores['cascade']-scores['always_reference'];a=sum(out[f][r['id']]['always_reference']['gpu_seconds'] for r in rows);b=sum(out[f][r['id']]['cascade']['gpu_seconds'] for r in rows)
  result[f]={'n':len(rows),'metrics_strict_factual_complete':{k:(v.mean(0)*100).tolist() for k,v in scores.items()},'gpu_reduction_percent':100*(a-b)/a,'exits':sum(out[f][r['id']]['cascade']['early_exit'] for r in rows),'metric_delta_pp':(delta.mean(0)*100).tolist(),'point_quality_within_1pp':bool(np.all(delta.mean(0)*100>=-1)),'metric_delta_primary_source_cluster95CI_pp':{k:paired_interval(scores['cascade'][:,i],scores['always_reference'][:,i],[r['source_group_id'] for r in rows]) for i,k in enumerate(KEYS)},'no_transfer_outcomes_used_for_training':True}
 (EXP/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
def main():
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--report',action='store_true');a=p.parse_args()
 if a.prepare:prepare()
 if a.report:
  report()
  from systems.b139_shared_prefix_controller.paired_audit import run
  run('http://127.0.0.1:8000/v1/chat/completions')
if __name__=='__main__':main()
