#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
from common.evaluation.score_answers import exact_match,word_f1
def recs(p):
 d={}
 for f in p.glob('*.json'):
  r=json.loads(f.read_text());d[r['id']]=r
 return d
def judges(p):
 d={}
 for f in p.glob('*.json'):
  r=json.loads(f.read_text());d[r['question_id']]=r['judge']
 return d
def metric(records,jmap):
 ids=set(records)&set(jmap); n=len(ids)
 if n!=1500:raise RuntimeError((n,len(records),len(jmap)))
 return {'records':n,'exact_match':sum(exact_match(records[q]['answer'],records[q]['reference_answer']) for q in ids)/n,'word_f1':sum(word_f1(records[q]['answer'],records[q]['reference_answer']) for q in ids)/n,'strict_count':sum(jmap[q]['correct'] for q in ids),'factual_count':sum(jmap[q]['factually_correct'] for q in ids),'complete_count':sum(jmap[q]['complete'] for q in ids)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--experiment',type=Path,required=True);a=ap.parse_args();e=a.experiment/'evaluation';arms=e/'arms'
 raw={};rmap={};jmap={}
 for fam in ('q3','q35'):
  for kind in ('base','b47'):
   name=f'{fam}_{kind}';rmap[name]=recs(arms/name/'records')
  for kind in ('prompt_b82','trained_b82'):
   name=f'{fam}_{kind}';rmap[name]=recs(e/name/'records')
  for name in (f'{fam}_base',f'{fam}_b47',f'{fam}_prompt_b82',f'{fam}_trained_b82'):jmap[name]=judges(e/'judgments'/name);raw[name]=metric(rmap[name],jmap[name])
  for route in ('b98','taxonomy'):
   name=f'{fam}_{route}'; rr=recs(arms/name/'records'); chosen={}
   for q,r in rr.items():chosen[q]=jmap[f'{fam}_trained_b82'][q] if r['selected_arm']=='b82' else jmap[f'{fam}_b47'][q]
   raw[name]=metric(rr,chosen);raw[name]['b82_routes']=sum(r['selected_arm']=='b82' for r in rr.values())
 truth={r['id']:r for r in (json.loads(x) for x in (a.experiment/'data/eval.jsonl').open())};pred={r['id']:r for r in (json.loads(x) for x in (a.experiment/'taxonomy/eval_predictions.jsonl').open())}
 tax={h:sum(pred[q][h]==truth[q][h] for q in truth)/len(truth) for h in ('planning_structure','answer_cardinality','terminal_operation','question_form')}
 policy=json.loads((a.experiment/'taxonomy/FROZEN_POLICY.json').read_text());result={'status':'PASS','suite':'balanced1500_heldout','judge':'Qwen3.5-27B','systems':raw,'taxonomy_evaluation_accuracy':tax,'frozen_taxonomy_policy':policy,'evaluation_used_for_training_or_calibration':False}
 (a.experiment/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
 labels={'q3':'Qwen3-2B','q35':'Qwen3.5-2B'};kinds=[('base','Base model'),('b47','B47'),('prompt_b82','Prompt-only B82'),('trained_b82','Trained B82'),('b98','Trained B82 + B98 selector'),('taxonomy','Trained B82 + new taxonomy router')]
 lines=['# Balanced 1,500 held-out evaluation','',f"Taxonomy router frozen from the separate 1,500-example training split. Selected method: `{policy['selected_router']}`.",'','| Family | System | B82 routes | EM | Word F1 | Strict | Factual | Complete |','|---|---|---:|---:|---:|---:|---:|---:|']
 for fam in ('q3','q35'):
  for kind,label in kinds:
   x=raw[f'{fam}_{kind}'];n=x['records']; routes=x.get('b82_routes',n if 'b82' in kind else 0);lines.append(f"| {labels[fam]} | {label} | {routes} | {100*x['exact_match']:.2f}% | {100*x['word_f1']:.2f}% | {100*x['strict_count']/n:.2f}% ({x['strict_count']}) | {100*x['factual_count']/n:.2f}% ({x['factual_count']}) | {100*x['complete_count']/n:.2f}% ({x['complete_count']}) |")
 lines+=['','## Taxonomy classifier held-out accuracy','', '| Head | Accuracy |','|---|---:|']+[f'| {h} | {100*v:.2f}% |' for h,v in tax.items()]
 (a.experiment/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main()
