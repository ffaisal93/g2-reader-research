"""Held-out replay quality plus actual shared-prefix execution and compute accounting."""
import hashlib,json,time
import joblib
import numpy as np
from systems.b139_shared_prefix_controller.run import EXP,FAMILIES,ARMS,PROFILES,PREFIX,COST,atomic
from systems.b139_shared_prefix_controller.learn import records,features,stop,predict,KEYS
from systems.b138_state_aware_cascade.canonical import key
from systems.b138_state_aware_cascade.report import paired_interval

def grade(qid,text):
 v=json.loads((EXP/'canonical/judgments'/('anonymous__'+key(qid,text)+'.json')).read_text())['judge']
 return np.array([float(v[k]) if text.strip() else 0. for k in KEYS])

def main():
 freeze=json.loads((EXP/'frozen/READY.json').read_text());assert freeze['question_hash']==hashlib.sha256((EXP/'data/questions.jsonl').read_bytes()).hexdigest()
 rows=[r for r in map(json.loads,(EXP/'data/questions.jsonl').read_text().splitlines()) if r['cascade_split']=='confirmation'];groups=[r['source_group_id'] for r in rows];output={};lines=['# Shared-prefix adaptive controller','','96 reserved questions per model. All policy choices frozen before confirmation grading. Counterfactual replay and actual conditional execution are both evaluated on all96 questions/model.','','| Model | Method | Strict correctness | Factual correctness | Completeness | Average | Logical calls |','|---|---|---:|---:|---:|---:|---:|']
 for family in FAMILIES:
  head=joblib.load(EXP/'frozen'/family/'head.joblib');profile=head['profile'];prefix=head['prefix'];ref=head['reference_profile'];values=records(family,rows)
  if head['kind']=='static':pred=np.zeros(len(rows));exit=np.ones(len(rows),bool);gatebatch=0.
  else:
   x=features(family,rows,values,prefix);start=time.perf_counter();pred=np.asarray(predict(head['model'],x,head['kind'])).reshape(-1);exit=stop(pred,head['margin'],[bool(v['answers'][prefix].strip()) for v in values]);gatebatch=time.perf_counter()-start
  scores={arm:np.array([grade(r['id'],v['answers'][arm]) for r,v in zip(rows,values)]) for arm in ARMS};selected=np.where(exit[:,None],scores[prefix],scores[profile]);scores['shared_prefix_controller']=selected;calls={**{a:1. for a in ['direct','visual']},**COST,'shared_prefix_controller':float(np.where(exit,1.,COST[profile]).mean())}
  eligible=np.array([bool(v['answers'][prefix].strip()) for v in values]);scores['format_only_gate_replay']=np.where(eligible[:,None],scores[prefix],scores[profile]);calls['format_only_gate_replay']=float(np.where(eligible,1.,COST[profile]).mean())
  random_order=sorted(np.flatnonzero(eligible),key=lambda i:hashlib.sha256(('b139-random-v1'+rows[i]['id']).encode()).hexdigest());random_exit=np.zeros(len(rows),bool);random_exit[random_order[:int(exit.sum())]]=True;scores['random_same_budget_replay']=np.where(random_exit[:,None],scores[prefix],scores[profile]);calls['random_same_budget_replay']=calls['shared_prefix_controller']
  methods={}
  for arm,s in scores.items():
   m=s.mean(0)*100;methods[arm]={'strict':float(m[0]),'factual':float(m[1]),'complete':float(m[2]),'average':float(m.mean()),'logical_calls':calls[arm]};lines.append('| {} | {} | {:.2f}% | {:.2f}% | {:.2f}% | {:.2f}% | {:.2f} |'.format(family,arm,*m,m.mean(),calls[arm]))
  routed=[];lookup={r['id']:i for i,r in enumerate(rows)}
  for i,(r,v) in enumerate(zip(rows,values)):
   arm=prefix if exit[i] else profile;item={'id':r['id'],'question':r['question'],'answer':v['answers'][arm],'selected_arm':arm,'early_exit':bool(exit[i]),'static_controller_bypass':head['kind']=='static','predicted_minimum_metric_gain':float(pred[i]) if head['kind']!='static' else None,'observed_scores':selected[i].tolist(),'canonical_key':key(r['id'],v['answers'][arm]),'provenance':'frozen-head replay, no reference at inference'};atomic(EXP/'evaluation'/family/'controller/records'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json'),item);routed.append(item)
  (EXP/'evaluation'/family/'ROUTED.jsonl').write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in routed))
  times=[json.loads(p.read_text()) for p in (EXP/'timing'/family).glob('*.json')];assert len(times)==len(rows);timing={};mismatch={mode:0 for mode in ['always_reference','always_selected','cascade']};actual={};actual_arrays={}
  for mode in mismatch:
   q={}
   for v in times:
    i=lookup[v['id']];arm=(prefix if exit[i] else profile) if mode=='cascade' else ref if mode=='always_reference' else profile;text=v[mode]['answer'];mismatch[mode]+=int(text.strip()!=values[i]['answers'][arm].strip());q[v['id']]=grade(v['id'],text)
   if q:actual_arrays[mode]=np.array([q[r['id']] for r in rows]);actual[mode]=(actual_arrays[mode].mean(0)*100).tolist()
  for mode,m in actual.items():
   nc=float(np.mean([v[mode]['calls'] for v in times]));methods[mode+'_actual']={'strict':m[0],'factual':m[1],'complete':m[2],'average':float(np.mean(m)),'logical_calls':nc};lines.append('| {} | {} actual | {:.2f}% | {:.2f}% | {:.2f}% | {:.2f}% | {:.2f} |'.format(family,mode,*m,np.mean(m),nc))
  for comparator in ['always_reference','always_selected']:
   timing[comparator]={}
   for metric in ['gpu_seconds','wall_seconds','estimated_parallel_critical_path_seconds','calls','input_tokens','output_tokens']:
    a=np.array([v[comparator][metric] for v in times]);b=np.array([v['cascade'][metric] for v in times]);timing[comparator][metric]={'baseline_mean':float(a.mean()),'controller_mean':float(b.mean()),'relative_reduction_percent':float(100*(a.sum()-b.sum())/max(a.sum(),1e-9))}
  actual_controller=actual_arrays['cascade'];actual_reference=actual_arrays['always_reference'];delta=(actual_controller-actual_reference).mean(0)*100;quality=bool(np.all(delta>=-1));work=all(timing[c]['gpu_seconds']['relative_reduction_percent']>=0 for c in timing)
  output[family]={'reference_profile':ref,'selected_profile':profile,'prefix':prefix,'methods':methods,'early_exits':int(exit.sum()),'n':len(rows),'delta_vs_frozen_reference_pp':delta.tolist(),'component_delta_cluster95CI_pp':{k:paired_interval(actual_controller[:,i],actual_reference[:,i],groups) for i,k in enumerate(KEYS)},'average_delta_cluster95CI_pp':paired_interval(actual_controller.mean(1),actual_reference.mean(1),groups),'point_quality_within_1pp':quality,'positive_measured_gpu_reduction_against_both_baselines':work,'pilot_point_targets_met':bool(quality and work),'population_noninferiority_proven':False,'timing_questions':len(times),'timing':timing,'actual_execution_scores_strict_factual_complete':actual,'actual_vs_replay_answer_mismatches':mismatch,'head_file_bytes':(EXP/'frozen'/family/'head.joblib').stat().st_size,'head_batch_seconds':gatebatch}
 atomic(EXP/'RESULTS.json',{'models':output,'confirmation_outcomes_used_for_training':False,'scope':'balanced synthetic primary-source-disjoint pilot; distractor images can overlap (see CANDIDATE_EXPOSURE_AUDIT.json); strict all-image-disjoint natural transfer and production parallel-serving timing remain separate checks'})
 lines+=['','## Actual conditional execution','','GPU time includes feature collection. Wall time is sequential HF execution; parallel critical paths are estimates, not actual parallel serving. Model/head loading is excluded equally.','','| Model | Frozen reference | Selected pipeline | Early exits | GPU reduction vs reference | GPU reduction vs selected static | Estimated parallel-path change vs reference |','|---|---|---|---:|---:|---:|---:|']
 for f,v in output.items():
  t=v['timing'];lines.append('| {} | {} | {} | {}/96 | {:.2f}% | {:.2f}% | {:.2f}% |'.format(f,v['reference_profile'],v['selected_profile'],v['early_exits'],t['always_reference']['gpu_seconds']['relative_reduction_percent'],t['always_selected']['gpu_seconds']['relative_reduction_percent'],t['always_reference']['estimated_parallel_critical_path_seconds']['relative_reduction_percent']))
 lines+=['','Primary relevant-source groups are disjoint, while retrieval distractors can overlap; see CANDIDATE_EXPOSURE_AUDIT.json. Point-target flags are pilot checks, not proof of population noninferiority. Source-group intervals, actual/replay agreement and natural-question transfer must be examined before broader success claims.'];(EXP/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(json.dumps(output,indent=2))
if __name__=='__main__':main()
