"""Paired diagnostic outcomes, full 64 denominators and differentiating cases."""
import json,time,statistics
from systems.b344_check_refine_candidate_pilot.common import *

def paired_interval(records, changes):
 import numpy as np
 groups={}
 for record,change in zip(records,changes):groups.setdefault(record['dataset'],[]).append(change)
 rng=np.random.default_rng(344);samples=np.zeros(10000)
 for values in groups.values():
  values=np.asarray(values);samples+=rng.choice(values,size=(10000,len(values)),replace=True).sum(1)
 return (np.quantile(samples*100/(3*len(records)),[.025,.975])).tolist()

def main(state=None):
 from systems.b138_state_aware_cascade.canonical import key
 state=state or json.loads((HERE/'STATE.json').read_text());rows=read(HERE/'INPUTS.jsonl');results={};cases=[]
 lines=['# Check-and-Refine candidate design: fast diagnostic','',
  'Phase: **'+state.get('phase','prepared')+'**','',
  '64 outcome-blind questions per model, balanced across five subsets. Frozen current source checker, full V+T evidence and unchanged current threshold for every variant. This isolates candidate/refinement design under that checker. It does not evaluate retrained checkers or a checker restricted to images.','',
  'Existing identical stage outputs are reused. Counts and stage time sums are diagnostic cost proxies, not measured fresh online latency. All 64 questions stay in the denominator; different-output cases are highlighted separately.','',
  '| Model | Variant | Answers | Strict | Factual | Complete | Avg3 | Avg3 delta vs current | Wins / losses / ties |','|---|---|---:|---:|---:|---:|---:|---:|---|']
 for family in MODELS:
  records=[json.loads((HERE/'full'/family/stem(r)).read_text()) for r in rows if (HERE/'full'/family/stem(r)).exists()]
  results[family]=dict(answers=len(records),variants={},reference_parity_failures=sum(v['current_reference_parity'] is not None and not all(v['current_reference_parity'].values()) for v in records))
  labels={}
  for record in records:
   for mode,v in record['modes'].items():
    p=HERE/'teacher/primary'/(key(record['id'],v['answer'])+'.json')
    if p.exists():labels[(record['id'],mode)]=[int(json.loads(p.read_text())['judge'][k]) for k in KEYS]
  allgraded=len(records)==64 and all((r['id'],m) in labels for r in records for m in r['modes'])
  results[family]['fully_graded']=allgraded
  names=list(VARIANTS)+['draft_joint','draft_visual','draft_text','always_refine_visual','always_refine_visual_text']
  for mode in names:
   available=[r for r in records if mode in r['modes']]
   if len(available)!=len(records):continue
   value=dict(n=len(available),refinements=sum(r['modes'][mode].get('refinement_executed',False) for r in available))
   if available and mode in VARIANTS:
    value['mean_generation_calls_proxy']=statistics.mean(r['modes'][mode]['generation_calls_proxy'] for r in available)
    value['mean_generation_work_seconds_proxy']=statistics.mean(r['modes'][mode]['generation_work_seconds_proxy'] for r in available)
   cells=['']*4;delta='';wlt=''
   if allgraded:
    quality=[labels[(r['id'],mode)] for r in available];base=[labels[(r['id'],'current_jt')] for r in available]
    scores=[100*sum(q[j] for q in quality)/64 for j in range(3)];avg=statistics.mean(scores)
    changes=[sum(q)-sum(b) for q,b in zip(quality,base)];wins=sum(d>0 for d in changes);losses=sum(d<0 for d in changes);ties=sum(d==0 for d in changes)
    value.update(percentages=scores,avg3=avg,delta_avg3_pp=100*sum(changes)/(3*64),wins=wins,losses=losses,ties=ties)
    value['paired_stratified_bootstrap_95ci_pp']=paired_interval(available,changes)
    cells=[f'{s:.2f}' for s in scores+[avg]];delta=f"{value['delta_avg3_pp']:+.2f}";wlt=f'{wins} / {losses} / {ties}'
   results[family]['variants'][mode]=value
   lines.append('| '+family+' | '+mode+' | '+str(len(available))+' | '+' | '.join(cells)+' | '+delta+' | '+wlt+' |')
  if allgraded:
   results[family]['candidate_coverage']=dict(visual_correct_when_joint_and_text_wrong=sum(labels[(r['id'],'draft_visual')][0] and not labels[(r['id'],'draft_joint')][0] and not labels[(r['id'],'draft_text')][0] for r in records),joint_correct_when_visual_and_text_wrong=sum(labels[(r['id'],'draft_joint')][0] and not labels[(r['id'],'draft_visual')][0] and not labels[(r['id'],'draft_text')][0] for r in records),text_correct_when_joint_wrong=sum(labels[(r['id'],'draft_text')][0] and not labels[(r['id'],'draft_joint')][0] for r in records))
   for r in records:
    base=labels[(r['id'],'current_jt')]
    changed={m:dict(answer=v['answer'],quality=labels[(r['id'],m)],selected=v.get('selected'),refined=v.get('refinement_executed')) for m,v in r['modes'].items() if m in VARIANTS and labels[(r['id'],m)]!=base}
    if changed:cases.append(dict(id=r['id'],family=family,dataset=r['dataset'],question=next(q['question'] for q in rows if q['id']==r['id']),current=r['modes']['current_jt'],current_quality=base,differences=changed))
 lines+=['','Full paired outcomes: `RESULTS.json`. Differentiating cases: `DIFFERENTIATING_CASES.json`. All candidate scores and source-stage provenance remain in `full/` and `banks/`.','',
  'J = joint image-and-text draft; V = visual draft; T = textual draft. `current_jt` starts with J+T; `joint_only` starts with J; `visual_only` starts with V and uses visual refinement; `visual_text_refinement` starts with V and uses visual plus textual refinement; `visual_text_pair` starts with V+T; `three_drafts` starts with J+V+T. The last two use visual refinement, anchored on V and J respectively.','',
  'The JSON also includes 10,000 paired bootstrap resamples within each subset. These exploratory intervals retain the balanced-panel weights and are not adjusted for testing multiple designs.','',
  'Positive differences are signals for a separately trained-checker follow-up, not proof of benchmark superiority. A frozen checker trained on joint/text proposals may favor its original candidate distribution. No threshold or configuration is fitted on these 64 outcomes.']
 (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n');atomic(HERE/'RESULTS.json',dict(models=results,screen_only=True,checker_retrained=False,balanced_cohort_not_population_average=True,unix=time.time()));atomic(HERE/'DIFFERENTIATING_CASES.json',cases)
 return all(v['fully_graded'] for v in results.values())
if __name__=='__main__':main()
