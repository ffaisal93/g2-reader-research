"""Frozen control outputs only; no fresh grades or quality-based decisions."""
import argparse,hashlib,json,os,time
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,context,answer,parse_page_ids
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b191_joint_first_value.collect import ROOT
HERE=ROOT/'experiments/b235_sealed_fresh_controls';SOURCE=ROOT/'experiments/b197_fresh_native_reserve';CAL=ROOT/'experiments/b156_native_source_clean_policy'
def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();source=CAL if a.smoke else SOURCE;split='calibration' if a.smoke else 'confirmation';rows=read(source/'splits'/split/'generation.jsonl')
 if a.smoke:rows=sorted(rows,key=lambda r:hashlib.sha256(('sealed235-reproduction'+r['id']).encode()).hexdigest())[:4]
 else:assert (HERE/'CONTROL_IMPLEMENTATION_VALIDATED.json').exists()
 rows=sorted(rows,key=lambda r:r['id'])[a.shard_index::a.num_shards];reader=None
 for row in rows:
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-85:return
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/('smoke' if a.smoke else 'sealed_controls')/a.family/name;r=json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'],family=a.family,split=split,source_group_id=row['source_group_id'],stages={},complete=False,reference_answer_is_generated_not_gold=True,online_teacher=False)
  if r['complete']:continue
  if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
  if 'joint' not in r['stages']:r['stages']['joint']=reader.generate(VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'],512)[0];atomic(dest,r)
  r['joint_answer']=r['stages']['joint']['answer'];q=row['question']
  if 'search' not in r['stages']:r['stages']['search']=reader.generate(PROMPTS['search'],'Original question: '+q,cap=160)[0];atomic(dest,r)
  if 'locate' not in r['stages']:r['stages']['locate']=reader.generate(PROMPTS['locate'],'Original question: '+q+'\nEvidence request: '+r['stages']['search']['answer'],row['candidate_pages'],192)[0];atomic(dest,r)
  r['selected_pages']=parse_page_ids(r['stages']['locate']['answer'],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']]
  if 'ground' not in r['stages']:r['stages']['ground']=reader.generate(PROMPTS['ground'],'Question: '+q,[p for p in row['candidate_pages'] if p['id'] in r['selected_pages']],320)[0];atomic(dest,r)
  if 'solve' not in r['stages']:r['stages']['solve']=reader.generate(BASE_SYSTEM,'Original question:\n'+q+'\n\nDirect answer draft from images and supporting text:\n'+r['joint_answer']+'\n\nGrounded visual evidence note:\n'+r['stages']['ground']['answer'],cap=512)[0];atomic(dest,r)
  r.update(reference_answer=answer(r['stages']['solve']['answer']).strip() or r['joint_answer'],complete=True,generation=r['stages']['joint'],continuation_trace=[r['stages'][s] for s in ['search','locate','ground','solve']],quality_feedback_used=False,collection_timings_not_matched_end_to_end_cost=True,answers_and_grades_not_for_policy_selection=True)
  if a.smoke:
   old=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/a.family/name).read_text());checks=dict(joint_parity=r['joint_answer']==old['joint_answer'],selected_mask_parity=set(r['selected_pages'])==set(old['selected_pages']),final_parity=r['reference_answer']==(old['reference_answer'].strip() or old['joint_answer']),raw_role_parity=all(r['stages'][s]['answer']==old['stages'][s]['answer'] for s in ['search','locate','ground','solve']));r['checks']=checks;atomic(dest,r);assert all(checks.values()),checks
  else:atomic(dest,r)
  print(json.dumps(dict(id=row['id'],family=a.family,complete=True,smoke=a.smoke,checks=r.get('checks'))),flush=True)
if __name__=='__main__':main()
