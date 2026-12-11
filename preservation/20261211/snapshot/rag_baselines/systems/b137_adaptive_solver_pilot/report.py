"""Audit fresh outcomes only after learners and per-question choices are frozen."""
import json,hashlib
from pathlib import Path
import numpy as np
import joblib
from systems.b137_adaptive_solver_pilot.learn import EXP,FAMILIES,ARMS,states,predict,judgments
from systems.b137_adaptive_solver_pilot.features import load_rows
from systems.b126_b116_text_supplement.run import atomic

def interval(d):
 rng=np.random.default_rng(137137);m=d[rng.integers(0,len(d),(20000,len(d)))].mean(axis=1);return [float(x) for x in np.quantile(m,[.025,.975])]
def score(x):return {'questions':len(x),'strict':float(x[:,0].mean()*100),'factual':float(x[:,1].mean()*100),'complete':float(x[:,2].mean()*100),'average':float(x.mean()*100)}
def select(js,choices):return np.stack([js[a][i] for i,a in enumerate(choices)])
def paired(a,b):
 return {'mean_delta_pp':float((a.mean(axis=1)-b.mean(axis=1)).mean()*100),'mean_interval95_pp':interval((a.mean(axis=1)-b.mean(axis=1))*100),'strict_delta_pp':float((a[:,0]-b[:,0]).mean()*100),'strict_repairs':int(((a[:,0]==1)&(b[:,0]==0)).sum()),'strict_harms':int(((a[:,0]==0)&(b[:,0]==1)).sum())}
def main():
 seal=json.loads((EXP/'frozen/READY.json').read_text());assert len(seal['families'])==3
 rows=[r for r in load_rows() if r['pilot_split']=='confirmation'];assert len(rows)==96;ids=[r['id'] for r in rows]
 results={};summary=['# Adaptive solver and cheap-draft escalation: fresh training-source pilot','',
 'Development:128previously observed questions. Confirmation:96new source documents with no relevant-image hash overlap. Frozen outcome regressors are fitted only on development. Neither benchmark outcomes nor confirmation labels are used for fitting, alternative selection or thresholds. Corpus: a shared pilot-local OCR/BM25 index, not the full benchmark corpus. These are exploratory source-held-out pilot results, not full-benchmark scores.','',
 'All final answer caps512; direct draft256. No27B model is deployed. Learned heads use sparse features or frozen110M BGE features plus ridge regression. Cached answers and their unchanged frozen-judge assessments are replayed to evaluate routing. Logical generative-call savings exclude feature-encoder compute and do not establish latency savings.','',
 '| Model | Method | Strict | Factual | Complete | Average | Generative calls/question |','|---|---|---:|---:|---:|---:|---:|']
 for f in FAMILIES:
  frozen=json.loads((EXP/'frozen'/f'{f}.json').read_text());modelpath=EXP/'frozen'/f'{f}.joblib';assert hashlib.sha256(modelpath.read_bytes()).hexdigest()==frozen['model_sha256']
  bundle=joblib.load(modelpath);v=states(f,rows)
  policy_indices=predict(bundle['policy'],v).argmax(axis=1);policy=[ARMS[i] for i in policy_indices]
  alternative=frozen['candidate_alternative'];use_b=predict(bundle['candidate'],v)>frozen['candidate']['threshold'];candidate=[alternative if b else 'preserve' for b in use_b]
  escalate=predict(bundle['early'],v)>frozen['early']['threshold'];early=['adaptive' if b else 'direct' for b in escalate]
  decisions={'family':f,'ids':ids,'policy_router':policy,'candidate_selector':candidate,'early_gate':early,'confirmation_outcomes_used':False,'frozen_model_sha256':frozen['model_sha256']}
  decisionpath=EXP/'decisions'/f'{f}.json'
  if decisionpath.exists():assert json.loads(decisionpath.read_text())==decisions
  else:atomic(decisionpath,decisions)
  # Per-question actions are immutable before reading any fresh outcome labels.
  js=judgments(f,ids);chosen={'learned_policy':select(js,policy),'learned_candidate':select(js,candidate),'early_exit':select(js,early)}
  fixed=frozen['best_fixed_on_development'];allmethods={**js,**chosen};res={a:score(x) for a,x in allmethods.items()}
  res['policy_oracle']={'average':float(np.stack([js[a].mean(axis=1) for a in ARMS],axis=1).max(axis=1).mean()*100),'deployable':False}
  res['direct_adaptive_oracle']={'average':float(np.stack([js[a].mean(axis=1) for a in ['direct','adaptive']],axis=1).max(axis=1).mean()*100),'deployable':False}
  paired_results={a:{'vs_preserve':paired(x,js['preserve']),'vs_dev_selected_fixed':paired(x,js[fixed])} for a,x in chosen.items()}
  early_pair=paired(chosen['early_exit'],js['adaptive']);calls=1+5*float(escalate.mean())
  results[f]={'frozen':frozen,'scores':res,'paired':paired_results,'early_vs_always_adaptive':early_pair,'early_escalation_fraction':float(escalate.mean()),'early_skip_fraction':float((~escalate).mean()),'early_mean_generative_calls':calls,'early_generative_call_reduction_percent':float((1-calls/6)*100),'chosen_policy_counts':{a:policy.count(a) for a in ARMS},'candidate_alternative':alternative,'best_fixed_selected_on_development':fixed,'decisions_sha256':hashlib.sha256(decisionpath.read_bytes()).hexdigest()}
  for method in ['direct','preserve','evidence_first','conservative','unanchored','adaptive','learned_policy','learned_candidate','early_exit']:
   r=res[method];cost=1 if method=='direct' else 7 if method=='learned_candidate' else calls if method=='early_exit' else 6
   summary.append('| '+f+' | '+method+' | '+' | '.join(f'{r[k]:.2f}%' for k in ['strict','factual','complete','average'])+f' | {cost:.2f} |')
 for f,r in results.items():
  summary+=['','## '+f,'', 'Best fixed solver chosen on development: `'+r['best_fixed_selected_on_development']+'`.','',
  'Learned policy versus that fixed solver: '+json.dumps(r['paired']['learned_policy']['vs_dev_selected_fixed'])+'.','',
  'Learned two-answer selector versus that fixed solver: '+json.dumps(r['paired']['learned_candidate']['vs_dev_selected_fixed'])+'.','',
  'Early gate versus always-adaptive: '+json.dumps(r['early_vs_always_adaptive'])+'.',
  f"Skips {r['early_skip_fraction']*100:.2f}% of planning routes; estimated generative-call reduction {r['early_generative_call_reduction_percent']:.2f}%. Encoder overhead is additional. No measured latency claim.",'',
  'Oracle composite ceilings (not deployable): policy '+f"{r['scores']['policy_oracle']['average']:.2f}%"+', direct/adaptive '+f"{r['scores']['direct_adaptive_oracle']['average']:.2f}%." ]
 atomic(EXP/'RESULTS.json',{'status':'complete','development':128,'fresh_confirmation':96,'models':results,'confirmation_used_for_fitting':False,'full_benchmark_used':False})
 (EXP/'RESULTS.md').write_text('\n'.join(summary)+'\n');print('\n'.join(summary),flush=True)
if __name__=='__main__':main()
