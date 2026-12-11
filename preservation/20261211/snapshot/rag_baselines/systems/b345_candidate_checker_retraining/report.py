import statistics,time,json
from systems.b345_candidate_checker_retraining.common import *

def main(state=None):
 from systems.b138_state_aware_cascade.canonical import key
 from systems.b344_check_refine_candidate_pilot.report import paired_interval
 state=state or json.loads((HERE/'STATE.json').read_text());rows=read(HERE/'INPUTS.jsonl');out={};cases=[]
 lines=['# Retrained Check-and-Refine candidate ablations','', 'Phase: **'+state.get('phase','prepared')+'**','',
  'Each design has its own verification-only LoRA, three quality readouts, ranking head and development-calibrated threshold. The 234 FIT and 134 CAL questions are public development data, separate from the benchmark. Visual-only checks use images only; the other checks use images and text.','',
  'This is a second balanced 64-question panel, excluding the frozen-checker pilot IDs. Question-level separation does not imply document-disjoint panels. Recorded generation reuse accelerates the diagnostic; timings are cost proxies rather than fresh online latency.','',
  'Checker sources are the initial retrieved bundle. The visual-text refinement variant can retrieve additional Search-query text, but those new chunks are not added to the cached checker prefix. This limits what that checker can verify.','',
  '| Model | Variant | Answers | Strict | Factual | Complete | Avg3 | Delta vs original current | Delta vs retrained current |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for family in BASE_MODELS:
  result={};labels={};records={}
  for variant_name in VARIANTS:
   folder=HERE/'variant_runs'/variant_name/'full'/family
   values=[json.loads((folder/stem(r)).read_text()) for r in rows if (folder/stem(r)).exists()];records[variant_name]={v['id']:v for v in values};result[variant_name]=dict(n=len(values))
   if len(values)!=64:continue
   quality=[]
   for v in values:
    path=HERE/'teacher/primary'/(key(v['id'],v['modes'][variant_name]['answer'])+'.json')
    if not path.exists():break
    quality.append([int(json.loads(path.read_text())['judge'][k]) for k in KEYS])
   if len(quality)==64:
    percentages=[100*sum(q[i] for q in quality)/64 for i in range(3)];result[variant_name].update(percentages=percentages,avg3=statistics.mean(percentages));labels[variant_name]={v['id']:q for v,q in zip(values,quality)}
  oldquality=[]
  for row in rows:
   p=ROOT/'experiments/b339_complete_model_suite/full'/family/stem(row)
   body=json.loads(p.read_text())['modes']['check_refine']['answer'];path=HERE/'teacher/primary'/(key(row['id'],body)+'.json')
   if not path.exists():break
   oldquality.append([int(json.loads(path.read_text())['judge'][k]) for k in KEYS])
  original_avg=100*sum(map(sum,oldquality))/(3*64) if len(oldquality)==64 else None
  matched=result['current_jt'].get('avg3')
  for v,data in result.items():
   scores=['']*4;delta1='';delta2=''
   if 'avg3' in data:
    scores=[f'{q:.2f}' for q in data['percentages']+[data['avg3']]]
    if original_avg is not None:data['delta_vs_original_pp']=data['avg3']-original_avg;delta1=f"{data['delta_vs_original_pp']:+.2f}"
    if matched is not None:data['delta_vs_retrained_control_pp']=data['avg3']-matched;delta2=f"{data['delta_vs_retrained_control_pp']:+.2f}"
    if len(oldquality)==64:
     changes=[sum(labels[v][r['id']])-sum(q) for r,q in zip(rows,oldquality)]
     data['paired_vs_original']=dict(wins=sum(d>0 for d in changes),losses=sum(d<0 for d in changes),ties=sum(d==0 for d in changes),exploratory_bootstrap_95ci_pp=paired_interval(rows,changes))
    if 'current_jt' in labels:
     changes=[sum(labels[v][r['id']])-sum(labels['current_jt'][r['id']]) for r in rows]
     data['paired_vs_retrained_control']=dict(wins=sum(d>0 for d in changes),losses=sum(d<0 for d in changes),ties=sum(d==0 for d in changes),exploratory_bootstrap_95ci_pp=paired_interval(rows,changes))
    saved=[records[v][r['id']]['modes'][v] for r in rows]
    data['refinements']=sum(t['refinement_executed'] for t in saved)
    data['mean_generation_calls_proxy']=statistics.mean(t['generation_calls_proxy'] for t in saved)
   checker_key=family+'__'+v
   if config_path(checker_key).exists():
    config=json.loads(config_path(checker_key).read_text());audit=json.loads((HERE/'training'/checker_key/'LABEL_AUDIT.json').read_text())
    data['checker']=dict(view=config['view'],feature=config['feature'],threshold=config['threshold'],supervised_fit_questions=audit['supervised_contexts'])
   lines.append('| '+family+' | '+v+' | '+str(data['n'])+' | '+' | '.join(scores)+' | '+delta1+' | '+delta2+' |')
  out[family]=dict(variants=result,original_current_avg3=original_avg)
  if len(labels)==6 and len(oldquality)==64:
   for row,old in zip(rows,oldquality):
    differences={v:dict(quality=labels[v][row['id']],answer=records[v][row['id']]['modes'][v]['answer'],selected=records[v][row['id']]['modes'][v]['selected']) for v in VARIANTS if labels[v][row['id']]!=old}
    if differences:cases.append(dict(id=row['id'],dataset=row['dataset'],family=family,question=row['question'],original_quality=old,differences=differences))
 lines+=['','All diagnostic examples and outcomes are preserved; no threshold is fit on these benchmark labels. A positive difference on 64 questions is a screening signal, not a claim of full-benchmark superiority. The JSON contains paired wins/losses and exploratory bootstrap intervals, without adjustment for multiple comparisons.','', 'Original current: deployed frozen J+T checker. Retrained current: J+T with the same new training/calibration procedure as the ablations. These separate architectural effects from changes in checker fitting. Calibration chooses either base or adapted source features before evaluation.']
 (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n');atomic(HERE/'RESULTS.json',dict(models=out,diagnostic_only=True,checker_retrained=True,unix=time.time()));atomic(HERE/'DIFFERENTIATING_CASES.json',cases)
 return all(all('avg3' in v for v in f['variants'].values()) and f['original_current_avg3'] is not None for f in out.values())
