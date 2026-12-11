"""Verified demonstrations for a fused KEEP-or-correct final role."""
import hashlib,json
from pathlib import Path
from difflib import SequenceMatcher
from transformers import AutoTokenizer
from systems.b266_source_supervised_cached_selector.data import ROOT,SOURCE,BANK
from systems.b156_native_source_clean_policy.native import read,write,atomic
HERE=ROOT/'experiments/b268_dual_verified_cached_solver'

def main():
 source={r['id']:r for r in read(SOURCE/'splits/fit/generation.jsonl')};proof={f:{r['id']:r for r in read(ROOT/'experiments/b265_source_aware_policy_labels/grades/fit'/(f+'.jsonl'))} for f in ['q3','q35']};candidates={};audit={};pairs={r['id']:r for r in read(ROOT/'experiments/b252_contrastive_evidence_edits/ACCEPTED_PAIRS.jsonl')};verified=read(ROOT/'experiments/b263_source_checked_recovery/AUGMENTATION.jsonl')
 legacy={f:{r['id']:r for r in read(ROOT/'experiments/b251_visual_value_critic/data'/(f+'.jsonl')) if r['split']=='fit'} for f in ['q3','q35']}
 for q in proof['q3']:
  pool=[]
  for family in ['q3','q35']:
   state=json.loads((BANK/'states/fit'/family/(hashlib.sha256(q.encode()).hexdigest()+'.json')).read_text());label=proof[family][q]
   for arm,field in [('joint','joint_answer'),('full','reference_answer')]:
    if label['valid'][arm] and all(label['source_grades'][arm]) and all(legacy[family][q]['grades'][arm]) and state[field].strip():pool.append(state[field])
  candidates[q]=sorted(set(pool))
 for family,modelname in [('q3','Qwen-Qwen3-VL-2B-Instruct'),('q35','Qwen-Qwen3.5-2B')]:
  tokenizer=AutoTokenizer.from_pretrained(str(ROOT.parent/'models'/modelname),local_files_only=True);rows=read(ROOT/'experiments/b262_cached_visual_selector/data'/(family+'.jsonl'));out=[];counts=dict(natural=0,natural_edit=0,intervention_edit=0,matched_keep=0,too_long_interventions_excluded=0)
  def fits(text):return len(tokenizer.encode('\n'+text,add_special_tokens=False))+2<=512
  for r in [r for r in rows if not r['intervention']]:
   r=dict(r,action='A',correction=None);r.pop('target',None)
   if r['split']=='fit':
    counts['natural']+=1;label=proof[family][r['id']];needs=(not all(legacy[family][r['id']]['grades']['joint'])) or (label['valid']['joint'] and not all(label['source_grades']['joint']));pool=[t for t in candidates[r['id']] if fits(t)]
    if needs and pool:
     target=min(pool,key=lambda t:(len(tokenizer.encode(t,add_special_tokens=False)),-SequenceMatcher(None,r['draft'],t).ratio(),hashlib.sha256(t.encode()).hexdigest()));r.update(action='B',correction=target);counts['natural_edit']+=1
    r['supervision']='Source-verified existing expert answer, or KEEP when no verified bounded correction established. KEEP is not a truth assertion.'
   out.append(r)
  for r in [r for r in verified if r['family']==family]:
   p=pairs[r['id']];target=p['positive_draft'];assert target==legacy[family][r['source_question_id']]['draft'] and all(legacy[family][r['source_question_id']]['grades']['joint'])
   if not fits(target):counts['too_long_interventions_excluded']+=1;continue
   row=source[r['source_question_id']];state=json.loads((BANK/'states/fit'/family/(hashlib.sha256(r['source_question_id'].encode()).hexdigest()+'.json')).read_text());common=dict(source_question_id=r['source_question_id'],source_group_id=r['source_group_id'],question=r['question'],candidate_pages=row['candidate_pages'],policy_chunks=row['policy_chunks'],split='fit',ground=state['stages']['ground']['answer'],intervention=True)
   out.append(dict(common,id=r['id'],draft=r['draft'],action='B',correction=target));out.append(dict(common,id=r['id']+'_supported_control',draft=target,action='A',correction=None));counts['intervention_edit']+=1;counts['matched_keep']+=1
  seen={};conflicts=set()
  for r in out:
   identity=(r['split'],r.get('source_question_id',r['id']),r['question'],r['draft'],r['ground'])
   if identity in seen:
    old=seen[identity]
    if old['action']!=r['action']:conflicts.add(identity)
    elif r['action']=='B' and len(tokenizer.encode(r['correction'],add_special_tokens=False))<len(tokenizer.encode(old['correction'],add_special_tokens=False)):seen[identity]=r
    continue
   r.pop('alternative',None);seen[identity]=r
  clean=[r for identity,r in seen.items() if identity not in conflicts];counts['conflicting_input_actions_excluded']=len(conflicts)
  fit=[r for r in clean if r['split']=='fit'];cal=[r for r in clean if r['split']=='calibration'];assert len(cal)==128;assert not {r['source_group_id'] for r in fit}&{r['source_group_id'] for r in cal};write(HERE/'data'/(family+'.jsonl'),clean);counts['final_fit']=len(fit);counts['final_edits']=sum(r['action']=='B' for r in fit);counts['calibration']=128;audit[family]=counts
 atomic(HERE/'DATA_AUDIT.json',dict(families=audit,teacher_sources_not_human_gold=True,reference_based_answer_and_source_checks_both_required_for_every_correction=True,no_new_teacher_generation=True,offline_expert_distillation=True,no_refined_candidate_available_to_online_solver=True,target_cap_includes_control_token_and_eos=True,no_target_truncation=True,base_prefix_frozen=True,no_eval_records_in_weight_updates=True))
if __name__=='__main__':main()
