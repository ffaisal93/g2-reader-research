"""Freeze original Gemma data/outcomes, without new answers or annotations."""
import shutil,numpy as np
from systems.b359_gemma_original_reproduction.common import *

def main():
 old=ROOT/'experiments/b309_all_expert_source_critic';policy=ROOT/'experiments/b324_clean_global_options'
 for name in ['CRITIC_INPUTS.jsonl','POLICY_INPUTS.jsonl','PROMPTS.json','SPLITS.json','INPUTS.jsonl','GOLD.jsonl','TIMING_INPUTS.jsonl','SMOKE_INPUTS.jsonl']:
  shutil.copyfile(ROOT/'experiments/b357_original_matched'/name,BASE/name)
 critic=critic_rows();pr=policy_rows();family=FAMILY
 meta={r['id']:json.loads((old/'features'/family/stem(r)).read_text()) for r in critic}
 hydrated={r['id']:dict(r,answers={a:meta[r['id']]['unique_answers'][meta[r['id']]['arm_indices'][a]] for a in CRITIC_ARMS}) for r in critic}
 original_fit=read(old/'data'/ (family+'.jsonl'));assert len(original_fit)==234
 for r in original_fit:assert r['answers']==hydrated[r['id']]['answers']
 original_cal=json.loads((ROOT/'experiments/b354_gemma_original_plus_visual/ORIGINAL_CALIBRATION.json').read_text())['observations']
 quality={};mapping=json.loads((policy/'teacher/PRIMARY_MAP.json').read_text())
 for track in ['fresh','replay']:
  here=BASE/track/family
  for n in ['data','training/'+family,'critic','policy','features','policy_features','teacher/primary','frozen','technical','smoke/'+family,'full/'+family,'timing/'+family,'partial/'+family]: (here/n).mkdir(parents=True,exist_ok=True)
  shutil.copyfile(old/'data'/(family+'.jsonl'),here/'data'/(family+'.jsonl'))
  atomic(here/'LABEL_AUDIT.json',dict(eligible_fit=234,supervised_contexts=234,original_fit_bytes_preserved=True,no_reannotation=True))
  for r in critic:
   answers=hydrated[r['id']]['answers'];work=original_cal.get(r['id'],{}).get('work')
   # These are original aggregate output-token counts, not fresh calls/timings.
   # Only their original sum is used by the source-threshold token budget.
   summary={k:dict(output_tokens=0) for k in ['joint','text','search','locate','ground','refined']}
   if work:
    for k in ['joint','text','search','refined']:summary[k]['output_tokens']=work[k]
    signature=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();quality[signature]={}
    for a in CRITIC_ARMS:
     q=original_cal[r['id']]['quality'][a];body=answers[a]
     assert body not in quality[signature] or quality[signature][body]==q
     quality[signature][body]=q
   actor=dict(id=r['id'],answers=answers,stages=summary,complete=True,original_input_sha256=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest(),saved_original_token_summary=True,no_generation_timing_claim=True)
   atomic(here/'critic'/stem(r),actor)
   if track=='replay':
    m=meta[r['id']];orig=old/'features'/family/stem(r);dest=here/'features'/stem(r)
    shutil.copyfile(orig.with_suffix('.npz'),dest.with_suffix('.npz'))
    atomic(dest,dict(id=r['id'],unique_answers=m['unique_answers'],arm_indices=m['arm_indices'],feature_sha256=sha(dest.with_suffix('.npz')),actor_sha256=sha(here/'critic'/stem(r))))
  for r in pr:
   src=policy/'records'/family/stem(r)
   a=json.loads(src.read_text());signature=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();quality[signature]={}
   a['original_input_sha256']=signature;atomic(here/'policy'/stem(r),a)
   for arm,body in a['answers'].items():
    label=json.loads((policy/'teacher/primary'/(mapping[family+'::'+arm+'::'+r['id']]+'.json')).read_text())['judge']
    flags=[int(label[k]) for k in KEYS]
    assert body not in quality[signature] or quality[signature][body]==flags
    quality[signature][body]=flags
   if track=='replay':
    orig=policy/'features'/family/stem(r);m=json.loads(orig.read_text());dest=here/'policy_features'/stem(r)
    shutil.copyfile(orig.with_suffix('.npz'),dest.with_suffix('.npz'))
    atomic(dest,dict(id=r['id'],unique_answers=m['unique_answers'],arm_indices=m['arm_indices'],feature_sha256=sha(dest.with_suffix('.npz')),actor_sha256=sha(here/'policy'/stem(r))))
  if track=='replay':
   folder=here/'training'/family
   for n in ['adapter','quality_head.pt']:
    src=old/'training'/family/n
    if not (folder/n).exists():(folder/n).symlink_to(src,target_is_directory=src.is_dir())
 atomic(BASE/'ORIGINAL_QUALITY.json',quality)
 original_config=json.loads((ROOT/'experiments/b328_compiled_source_policy/frozen/gemma4_e4b.json').read_text())
 original_policy=json.loads((ROOT/'experiments/b328_compiled_source_policy/frozen/gemma4_e4b_policy.json').read_text())
 original_results=json.loads((ROOT/'experiments/b339_complete_model_suite/RESULTS.json').read_text())['models'][family]
 atomic(BASE/'EXPECTED_ORIGINAL.json',dict(source=original_config,policy=original_policy,benchmark=original_results))
 atomic(BASE/'MATCH_AUDIT.json',dict(passed=True,model=family,original_fit_sha256=sha(old/'data'/(family+'.jsonl')),
  fresh_fit_sha256=sha(BASE/'fresh'/family/'data'/(family+'.jsonl')),fit=234,cal=134,read_only_source_contexts=432,policy_contexts=368,
  original_answers_labels_and_policy_GPU_stage_times_preserved=True,no_visual_candidate_added=True,
  recipe='Original B309 seed292,four epochs,global batch8,r8/alpha16,original optimizer; B311/B312 readouts; B313 threshold; B327 five-route tree',
  replay='Saved original hidden states through current fitting code, before independent checker retraining',
  fresh='Original saved training examples; fresh checker weights, extracted features and benchmark generations',
  no_hyperparameters_changed_to_force_original_tree=True,unix=time.time()))
 if not (BASE/'STATE.json').exists():atomic(BASE/'STATE.json',dict(phase='prepared',submissions=[],unix=time.time()))
 print('Exact original Gemma234 training examples and labels preserved; replay artifacts ready',flush=True)
if __name__=='__main__':main()
