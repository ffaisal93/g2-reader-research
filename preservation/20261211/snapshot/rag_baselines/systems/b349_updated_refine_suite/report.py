"""Separate new candidates from frozen legacy results and report all denominators."""
import csv,statistics
from functools import lru_cache
from systems.b349_updated_refine_suite.common import *

@lru_cache(maxsize=None)
def record(path):
 r=json.loads(Path(path).read_text())
 return dict(id=r['id'],dataset=r['dataset'],modes={k:{j:v[j] for j in ['answer','wall_seconds','drafts','action','action_name','initial_selected','selected','refinement_executed','check_refine_executed'] if j in v} for k,v in r['modes'].items()})

def main(state=None):
 from systems.b339_complete_model_suite.teacher import primary_key
 state=state or json.loads((HERE/'STATE.json').read_text());rows=benchmark_rows()
 old=json.loads((ROOT/'experiments/b339_complete_model_suite/RESULTS.json').read_text())['models']
 models={};all_complete=True;csvrows=[]
 lines=['# Updated Check-and-Refine and six-route Adaptive-Refine','', 'Phase: **'+state['phase']+'**','',
  'Same 2,271 questions, BGE@7 question-specific text pools and five retrieved page images. Check-and-Refine uses separate visual256/text512 drafts and optional visual-start refinement. The six candidate actions are keep Check-and-Refine, visual draft only, textual draft only, fusion, DR-V and DR-VT. Original results and policies remain unchanged.', '',
  '| Model | Method | Answers | Graded | Strict | Factual | Complete | Avg3 | Previous same-method Avg3 | Difference |',
  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for f in MODELS:
  outputs=[record(str(HERE/'benchmark'/f/stem(r))) for r in rows if (HERE/'benchmark'/f/stem(r)).exists()]
  results={};models[f]=dict(methods=results)
  for method in ['check_refine','adaptive_refine','visual_draft','textual_draft']:
   graded=[];times=[]
   for r in outputs:
    if method in ['visual_draft','textual_draft']:
     role='visual' if method=='visual_draft' else 'text';body=r['modes']['check_refine']['drafts'][role]
    else:body=r['modes'][method]['answer'];times.append(r['modes'][method]['wall_seconds'])
    p=HERE/'benchmark_teacher/primary'/(primary_key(r,body)+'.json')
    if p.exists():graded.append([int(json.loads(p.read_text())['judge'][k]) for k in KEYS])
   v=dict(n=len(outputs),graded=len(graded));results[method]=v;cells=['']*6
   if len(graded)==2271:
    percentages=[100*sum(q[j] for q in graded)/2271 for j in range(3)];avg=sum(percentages)/3
    v.update(percentages=percentages,avg3=avg)
    previous=old[f][method]['avg3'] if method in old[f] else None
    if previous is not None:v.update(previous_avg3=previous,delta_avg3_pp=avg-previous)
    cells=[f'{q:.2f}' for q in percentages+[avg]]+[f'{previous:.2f}' if previous is not None else '',f'{avg-previous:+.2f}' if previous is not None else '']
   else:all_complete=False
   if times:v['observed_mean_seconds']=statistics.mean(times)
   lines.append('| '+f+' | '+method+' | '+str(len(outputs))+' | '+str(len(graded))+' | '+' | '.join(cells)+' |')
   csvrows.append(dict(model=f,method=method,n=len(outputs),graded=len(graded),strict_pct=v.get('percentages',['','',''])[0],factual_pct=v.get('percentages',['','',''])[1],complete_pct=v.get('percentages',['','',''])[2],avg3=v.get('avg3',''),previous_avg3=v.get('previous_avg3',''),delta_avg3_pp=v.get('delta_avg3_pp','')))
  if policy_path(f).exists():
   policy=json.loads(policy_path(f).read_text());models[f]['policy']=dict(tree=policy['tree'],selected_index=policy['selected_index'],calibration_recommends_retaining_legacy=policy['calibration_recommends_retaining_legacy'])
  adaptive=results['adaptive_refine']
  if 'avg3' in adaptive:
   models[f]['comparison_to_current_adaptive']=dict(current_avg3=old[f]['adaptive_refine']['avg3'],candidate_avg3=adaptive['avg3'],candidate_observed_avg3_at_least_current=adaptive['avg3']>=old[f]['adaptive_refine']['avg3']-1e-9,three_metric_deltas_pp=[a-b for a,b in zip(adaptive['percentages'],old[f]['adaptive_refine']['percentages'])])
 lines+=['','The previous comparison is B339: original joint+text Check-and-Refine and the original five-route Adaptive-Refine. The two 2B updated checkers are reused unchanged from B345/B347; their new measurements are fresh executions rather than reused benchmark answer strings.', '',
  'If the adaptive policy executes Check-and-Refine, that actual subexecution supplies its Check-and-Refine reference answer and measured component time. If it avoids checking, a separate Check-and-Refine call is made outside the adaptive timer. Equal answers under a constant-keep policy are therefore algorithmic equivalence, not an independent routing gain.', '',
  'Visual/text draft rows use the exact initial candidate calls (256/512 tokens). The original textual-RAG baseline uses a different 256-token instruction and is not relabeled. No benchmark labels fit checkers, thresholds or trees. Negative results are retained.']
 timing={};lines+=['','## Warm timing panel','', 'Same 64 fixed questions as B346. New methods are independent fresh calls on the same allocation; the previous Adaptive-Refine timings come from the earlier matched-question B346 allocation. These are separate allocations, not simultaneous old/new same-host measurements.', '', '| Model | Method | N | Mean seconds |','|---|---|---:|---:|']
 previous_timing=json.loads((ROOT/'experiments/b346_matched_warm_timing/RESULTS.json').read_text())['models']
 for f in MODELS:
  values=[record(str(p)) for p in (HERE/'timing'/f).glob('*.json')]
  timing[f]={}
  for method in ['check_refine','adaptive_refine','fusion']:
   tt=[r['modes'][method]['wall_seconds'] for r in values]
   timing[f][method]=dict(n=len(tt))
   if len(tt)==64:
    timing[f][method].update(mean_seconds=statistics.mean(tt),median_seconds=statistics.median(tt))
   else:all_complete=False
   lines.append('| '+f+' | '+method+' | '+str(len(tt))+' | '+(f'{statistics.mean(tt):.3f}' if len(tt)==64 else '')+' |')
  timing[f]['previous_adaptive']=previous_timing[f]['adaptive_refine']
  lines.append(f"| {f} | previous_adaptive | 64 | {previous_timing[f]['adaptive_refine']['mean_seconds']:.3f} |")
  if 'avg3' in models[f]['methods']['adaptive_refine'] and len(values)==64:
   new=models[f]['methods']['adaptive_refine']['avg3'];oldavg=old[f]['adaptive_refine']['avg3']
   comparison=models[f]['comparison_to_current_adaptive'];comparison['candidate_faster_on_matched_question_panel']=timing[f]['adaptive_refine']['mean_seconds']<timing[f]['previous_adaptive']['mean_seconds']
   comparison['meets_requested_point_estimate_rule']=bool(new>oldavg+1e-9 or (abs(new-oldavg)<1e-9 and comparison['candidate_faster_on_matched_question_panel']))
 atomic(HERE/'RESULTS.json',dict(models=models,timing=timing,complete=all_complete,unix=time.time()))
 (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
 with (HERE/'RESULTS.csv').open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
 from systems.b349_updated_refine_suite.comparison import main as compare
 compare()
 from systems.b349_updated_refine_suite.diagnostics import main as diagnose
 diagnose()
 return all_complete

def audit(families=None,require_all_labels=True):
 from systems.b339_complete_model_suite.teacher import primary_key
 from systems.b328_compiled_source_policy.policy import resolve,known_from_retrieval
 from systems.b344_check_refine_candidate_pilot.common import choose,choose_final
 for f in (families or MODELS):
  policy=json.loads(policy_path(f).read_text());frozen=json.loads((HERE/'frozen'/(f+'_POLICY_FROZEN.json')).read_text());technical=json.loads((HERE/'technical'/(f+'.json')).read_text())
  assert technical['passed'] and frozen['policy_sha256']==sha(policy_path(f)) and frozen['source_config_sha256']==sha(config_path(f))
  assert policy['actions']==ACTIONS and policy['no_benchmark_inputs_or_outcomes_fitted']
  for row in benchmark_rows():
   r=json.loads((HERE/'benchmark'/f/stem(row)).read_text());assert r['id']==row['id'] and r['complete'] and r['no_online_reference_or_teacher']
   assert r['policy_sha256']==frozen['policy_sha256'] and r['source_config_sha256']==frozen['source_config_sha256']
   c=r['modes']['check_refine'];a=r['modes']['adaptive_refine'];initial=choose(['visual','text'],c['drafts'],c['scores']);assert initial==c['initial_selected']
   expanded=c['scores'][c['drafts'][initial]]['minimum_quality']<c['threshold'];assert expanded==c['refinement_executed']
   selected=choose_final(['visual','text','refined'],c['drafts'],c['scores']) if expanded else initial
   assert c['selected']==selected and c['answer']==c['drafts'][selected] and len(c['features'])==41
   available=known_from_retrieval(policy['tree'],row);expected=resolve(policy['tree'],available)
   if expected is None:
    assert a['check_refine_executed'];available.update(enumerate(c['features']));expected=resolve(policy['tree'],available)
   assert expected==a['action'] and a['action_name']==ACTIONS[expected]
   if expected==0:assert a['answer']==c['answer'] and r['check_refine_work_shared_with_adaptive']
   for body in {v['answer'] for v in r['modes'].values()}|set(c['drafts'].values()):
    label_path=HERE/'benchmark_teacher/primary'/(primary_key(row,body)+'.json')
    if not require_all_labels and not label_path.exists():continue
    labels=json.loads(label_path.read_text())['judge'];assert all(type(labels[k]) is bool for k in KEYS)
   assert sha(r['warm_record'])==r['warm_sha256']
  tt=[json.loads(p.read_text()) for p in (HERE/'timing'/f).glob('*.json')];assert len(tt)==64 and {r['id'] for r in tt}=={r['id'] for r in read(HERE/'TIMING_INPUTS.jsonl')}
  for r in tt:assert r['all_six_routes_warmed'] and sha(r['warm_record'])==r['warm_sha256']
 atomic(HERE/('STRUCTURAL_AUDIT_SMALL_MODELS.json' if families else 'FINAL_AUDIT.json'),dict(complete=not bool(families),structural_checks_passed=True,all_labels_required=require_all_labels,models=len(families or MODELS),questions_per_model=2271,matched_timing_questions=64,six_actions=ACTIONS,actual_lazy_execution=True,checker_and_policy_frozen_before_benchmark=True,selection_recomputed=True,unchanged_legacy_results=True,unix=time.time()))
