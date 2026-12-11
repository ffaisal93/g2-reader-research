"""Freeze policy from selection labels; only then inspect confirmation labels."""
import json,hashlib,fcntl
from pathlib import Path
import numpy as np
from systems.b135_training_policy_pilot.run import EXP,ROOT,POLICIES
from systems.b126_b116_text_supplement.run import load,metrics,atomic
MODELS=['q3','q35','gemma3_4b','gemma4_e4b','smolvlm2_22b'];ARMS=list(POLICIES)

def scores(j,ids):return metrics(j[q] for q in ids)
def differences(a,b,ids):
 keys=['correct','factually_correct','complete'];return np.array([sum(int(a[q]['judge'][k])-int(b[q]['judge'][k]) for k in keys)/3 for q in ids])*100

def interval(d,seed):
 rng=np.random.default_rng(seed);means=d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1)
 return [float(v) for v in np.quantile(means,[.025,.975])]

def main():
 rows=[json.loads(l) for l in (EXP/'data/questions.jsonl').open()];parts={s:[r['id'] for r in rows if r['pilot_split']==s] for s in ['selection','confirmation']}
 result={};lines=['# Training-only solver-policy pilot','',
 '128 questions from balanced training sources: 64 policy-selection and 64 confirmation questions, with separate source documents. Five base models; three policies; identical per-model cached drafts and evidence. All solvers512 tokens. No benchmark outcomes enter policy selection. The OCR/BM25 corpus is pilot-local and differs from the full benchmark retrieval corpus; only slides and SPIQA table-binding sources are represented. Candidate policy design was motivated by earlier benchmark diagnostics; only the per-model selection is training-source-based. These are exploratory diagnostics, not a new full-benchmark result.','',
 'Score = mean(Strict, Factual, Complete). Freeze the highest selection-score challenger only if its paired bootstrap95% interval for improvement over preserve is above zero; otherwise retain preserve. Confirmation labels never change this decision.','',
 '| Model | Selection winner | Frozen policy | Confirmation best | Frozen confirmation average | Delta vs preserve (pp) | Confirmation interval |','|---|---|---|---|---:|---:|---|']
 for family in MODELS:
  if any(len(list((EXP/'evaluation'/family/a/'judgments').glob('*.json')))!=128 for a in ARMS):continue
  js={}
  for a in ARMS:
   p=load(EXP/'evaluation'/family/a/'records');j=load(EXP/'evaluation'/family/a/'judgments','question_id');assert set(p)==set(j)=={r['id'] for r in rows};js[a]=j
  sel={a:scores(j,parts['selection']) for a,j in js.items()}
  winner=max(ARMS,key=lambda a:sel[a]['average']);delta=differences(js[winner],js['preserve'],parts['selection']);ci=interval(delta,1337)
  chosen=winner if winner!='preserve' and ci[0]>0 else 'preserve'
  decision={'family':family,'selection_questions':64,'selection_scores':sel,'selection_winner':winner,'paired_selection_delta_pp':float(delta.mean()),'paired_selection_interval':ci,'selected_policy':chosen,'prompt_sha256':hashlib.sha256(POLICIES[chosen].encode()).hexdigest(),'benchmark_outcomes_used':False,'confirmation_outcomes_used':False,'deployment_extra_calls':0}
  freeze=EXP/'frozen'/f'{family}.json'
  if freeze.exists():assert json.loads(freeze.read_text())==decision
  else:atomic(freeze,decision)
  # Decision is immutable before confirmation outcomes are summarized.
  confirm={a:scores(j,parts['confirmation']) for a,j in js.items()}
  best_score=max(v['average'] for v in confirm.values())
  best_arms=[a for a in ARMS if abs(confirm[a]['average']-best_score)<1e-9]
  best=' / '.join(best_arms)
  d=differences(js[chosen],js['preserve'],parts['confirmation']);cci=interval(d,1338)
  comparisons={}
  for arm in ARMS:
   differences_arm=differences(js[arm],js['preserve'],parts['confirmation'])
   comparisons[arm]={'delta_pp':float(differences_arm.mean()),'interval':interval(differences_arm,1338)}
  result[family]={'frozen':decision,'confirmation':confirm,'confirmation_best':best,'confirmation_best_policies':best_arms,'selected_confirmation_delta_pp':float(d.mean()),'selected_confirmation_interval':cci,'confirmation_policy_deltas':comparisons,'selection_winner_matches_confirmation_best':winner in best_arms}
  lines.append('| {} | {} | {} | {} | {:.2f}% | {:+.2f} | [{:+.2f}, {:+.2f}] |'.format(family,winner,chosen,best,confirm[chosen]['average'],d.mean(),*cci))
 for family,r in result.items():
  lines+=['','## '+family,'','| Split | Policy | Strict | Factual | Complete | Average |','|---|---|---:|---:|---:|---:|']
  for split,v in [('selection',r['frozen']['selection_scores']),('confirmation',r['confirmation'])]:
   for arm in ARMS:
    s=v[arm];lines+=['| '+split+' | '+arm+' | '+' | '.join('{:.2f}%'.format(s[k]['percent']) for k in ['correct','factually_correct','complete'])+' | {:.2f}% |'.format(s['average'])]
 if not result:return
 if len(result)==5:
  lines+=['','## Finding','',
   'The expected family rule (preserve for Qwen, evidence-first for Gemma, conservative for SmolVLM) was not confirmed. Qwen3 and Qwen3.5 select evidence-first by point estimate; Gemma3 selects conservative; Gemma4 and SmolVLM select preserve. No challenger clears the pre-set paired selection confidence threshold, so the frozen procedure retains preserve for all five models. On confirmation, evidence-first gains 1.56 percentage points for Qwen3, Gemma3 and SmolVLM and ties preserve for Qwen3.5 and Gemma4; all five paired confidence intervals include zero. No deployment policy was changed. A larger development sample with the deployment retrieval corpus is needed before claiming dependable per-model policy calibration.','']
 atomic(EXP/'RESULTS.json',{'status':'complete' if len(result)==5 else 'partial','models':result,'questions':128,'confirmation_used_for_selection':False})
 (EXP/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
if __name__=='__main__':
 with (EXP/'REPORT.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);main()
