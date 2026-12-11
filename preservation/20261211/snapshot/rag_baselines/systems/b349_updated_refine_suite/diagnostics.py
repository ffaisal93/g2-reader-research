"""Full-denominator draft-selection and refinement diagnostics; never fit policies."""
from collections import Counter
from systems.b349_updated_refine_suite.common import *

def main():
 from systems.b349_updated_refine_suite.report import record
 from systems.b339_complete_model_suite.teacher import primary_key
 summary=json.loads((HERE/'RESULTS.json').read_text());result={}
 lines=['# Full-benchmark checker diagnostics','',
  'These measurements use the same 2,271 questions and the frozen reference-based judge. They describe observed choices, not verified source faithfulness. No checker, threshold or route policy is fitted using these outcomes.', '',
  '| Model | Initial visual / text | Refinement % | Final visual / text / revised | Route actions |',
  '|---|---|---:|---|---|']
 for f in MODELS:
  paths=[HERE/'benchmark'/f/stem(r) for r in benchmark_rows()]
  if not all(p.exists() for p in paths):result[f]=dict(complete=False);continue
  rows=[record(str(p)) for p in paths];initial=Counter(r['modes']['check_refine']['initial_selected'] for r in rows)
  final=Counter(r['modes']['check_refine']['selected'] for r in rows)
  routes=Counter(r['modes']['adaptive_refine']['action_name'] for r in rows)
  refined=sum(r['modes']['check_refine']['refinement_executed'] for r in rows)
  v=dict(n=2271,initial_selection=dict(initial),final_selection=dict(final),refined=refined,refinement_percent=100*refined/2271,route_actions=dict(routes),quality_complete=False);result[f]=v
  lines.append('| '+MODELS[f]['name']+' | '+str(initial.get('visual',0))+' / '+str(initial.get('text',0))+f' | {100*refined/2271:.2f} | '+str(final.get('visual',0))+' / '+str(final.get('text',0))+' / '+str(final.get('refined',0))+' | '+', '.join(k+': '+str(n) for k,n in routes.items())+' |')
  methods=summary['models'][f]['methods']
  if not all(methods[k].get('graded')==2271 for k in ['visual_draft','textual_draft','check_refine']):continue
  pairs=[];initial_labels=[];final_labels=[];recovered=lost=0
  for row,r in zip(benchmark_rows(),rows):
   c=r['modes']['check_refine']
   def label(body):return [int(json.loads((HERE/'benchmark_teacher/primary'/(primary_key(row,body)+'.json')).read_text())['judge'][k]) for k in KEYS]
   vl=label(c['drafts']['visual']);tl=label(c['drafts']['text']);il=vl if c['initial_selected']=='visual' else tl;fl=label(c['answer'])
   initial_labels.append(il);final_labels.append(fl)
   if vl[0]!=tl[0]:pairs.append((vl[0],tl[0],il[0]))
   recovered+=int(not il[0] and fl[0]);lost+=int(il[0] and not fl[0])
  def scores(values):return [100*sum(r[k] for r in values)/2271 for k in range(3)]
  before=scores(initial_labels);after=scores(final_labels)
  v.update(quality_complete=True,initial_selected_percentages=before,delivered_percentages=after,
   initial_avg3=sum(before)/3,delivered_avg3=sum(after)/3,refinement_and_final_selection_avg3_delta_pp=(sum(after)-sum(before))/3,
   strict_recovered=recovered,strict_lost=lost,exactly_one_correct_cases=len(pairs),
   ranking_accuracy_exactly_one_correct_pct=100*sum(p[2] for p in pairs)/len(pairs) if pairs else None,
   always_visual_accuracy_same_cases_pct=100*sum(p[0] for p in pairs)/len(pairs) if pairs else None,
   always_text_accuracy_same_cases_pct=100*sum(p[1] for p in pairs)/len(pairs) if pairs else None)
 configs={}
 lines+=['','## Frozen checker configuration','',
  '| Model | Usable source-supervision fitting questions | Verification features | Refinement threshold |',
  '|---|---:|---|---:|']
 for f in MODELS:
  if not config_path(f).exists():continue
  config=json.loads(config_path(f).read_text());training=Path(config['adapter']).parent/'CONFIG.json'
  fit=json.loads(training.read_text())
  configs[f]=dict(usable_source_supervision_questions=fit['contexts'],verification_features=config['feature'],
   trained_adapter_used_online=config['feature']=='adapted',refinement_threshold=config['threshold'])
  lines.append('| '+MODELS[f]['name']+f" | {fit['contexts']} | {config['feature']} | {config['threshold']!r} |")
 lines+=['','The public fitting pool contains 234 questions. Source-supervision counts exclude questions without usable source-teacher labels. Calibration selects either adapter-modified verification features or frozen-base features; both options use trained quality and ranking readouts. Frozen-base features do not activate the verification adapter online. A zero threshold disables refinement.']
 lines+=['','## Selection quality and changes after refinement','',
  'Quality cells are populated only after all visual drafts, textual drafts and delivered answers for a model are graded. Ranking accuracy uses only questions where exactly one initial draft is judged correct; both fixed-choice comparators use that same subset. Recovered/lost counts compare the initially selected draft with the final delivered answer.', '',
  '| Model | One-correct cases | Checker % | Always visual % | Always text % | Initial Avg3 | Delivered Avg3 | Strict recovered / lost |',
  '|---|---:|---:|---:|---:|---:|---:|---|']
 for f,v in result.items():
  if not v.get('quality_complete'):lines.append('| '+MODELS[f]['name']+' | | | | | | | |');continue
  fields=[str(v['exactly_one_correct_cases'])]+[f'{v[k]:.2f}' if v[k] is not None else '' for k in ['ranking_accuracy_exactly_one_correct_pct','always_visual_accuracy_same_cases_pct','always_text_accuracy_same_cases_pct','initial_avg3','delivered_avg3']]+[str(v['strict_recovered'])+' / '+str(v['strict_lost'])]
  lines.append('| '+MODELS[f]['name']+' | '+' | '.join(fields)+' |')
 atomic(HERE/'DIAGNOSTICS.json',dict(models=result,checker_configs=configs,quality_questions=2271,no_policy_fitting_from_benchmark=True,unix=time.time()))
 (HERE/'DIAGNOSTICS.md').write_text('\n'.join(lines)+'\n')
