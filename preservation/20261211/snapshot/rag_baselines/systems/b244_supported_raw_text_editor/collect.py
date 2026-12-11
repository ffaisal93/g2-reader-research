"""Collect the frozen one-call solver; no reference answer is used as input."""
import argparse,hashlib,json,os,time
from systems.b244_supported_raw_text_editor.data import ROOT,HERE,SOURCE as CAL
from systems.b244_supported_raw_text_editor.policy import generate
from systems.b156_native_source_clean_policy.native import read,atomic
SOURCE=ROOT/'experiments/b197_fresh_native_reserve'
def observed(family,name,smoke):
 if not smoke:
  r=json.loads((ROOT/'experiments/b243_frozen_native_controller/records'/family/name).read_text());return r['joint_answer'],r['ground']['answer']
 exp,arm=('b209_calibrated_page_budget','selected') if family=='q3' else ('b223_identity_search_calibration','direct_locate');r=json.loads((ROOT/'experiments'/exp/'records'/family/name).read_text());v=r['arms'][arm]
 ground=v['grounding'][0]['answer'] if v.get('grounding') else json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/family/name).read_text())['stages']['ground']['answer']
 return r['joint_answer'],ground
def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();cfg=json.loads((HERE/'FROZEN.json').read_text())['families'][a.family];t=cfg['threshold'];t=float('-inf') if t=='always_edit' else float('inf') if t=='always_keep' else float(t);source=CAL if a.smoke else SOURCE;split='calibration' if a.smoke else 'confirmation';rows=read(source/'splits'/split/'generation.jsonl');reader=None
 if a.smoke:
  groups={False:[],True:[]}
  for row in rows:
   name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';r=json.loads((HERE/'calibration'/a.family/name).read_text());groups[r['policies'][cfg['policy']]['score']>t].append(row)
  rows=sum([sorted(v,key=lambda r:hashlib.sha256(('keep244-smoke'+r['id']).encode()).hexdigest())[:4] for v in groups.values()],[]);assert len(rows)==8
 else:assert (HERE/'RUNTIME_SMOKE_PASS.json').exists()
 for row in sorted(rows,key=lambda r:r['id'])[a.shard_index::a.num_shards]:
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-80:return
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/('smoke' if a.smoke else 'fresh')/a.family/name
  if dest.exists():continue
  if reader is None:
   reader=Reader(a.family,a.model)
   if cfg.get('adapter'):
    from peft import PeftModel
    reader.model=PeftModel.from_pretrained(reader.model,cfg['adapter'],local_files_only=True).eval()
   reader.generate('','Reply OK.',cap=1)
  joint,ground=observed(a.family,name,a.smoke);v=generate(reader,row,joint,ground,t);r=dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],joint_answer=joint,answer=v['selected_answer'],comparison_score=v['policy_score'],keep=v['keep'],generation=v,policy=cfg['policy'],freeze_sha256=hashlib.sha256((HERE/'FROZEN.json').read_bytes()).hexdigest(),online_teacher=False,smoke=a.smoke,grounding_and_joint_exact_input_cache_reuse=True,not_actual_end_to_end_cost=True)
  if a.smoke:
   old=json.loads((HERE/'calibration'/a.family/name).read_text())['policies'][cfg['policy']];expected=old['edit_answer'] if old['score']>t else joint;r['checks']=dict(score_parity=abs(v['policy_score']-old['score'])<1e-6,conditional_answer_matches_counterfactual=expected==r['answer'],keep_stops_one_token=not r['keep'] or v['output_tokens']==1)
  atomic(dest,r)
  if a.smoke:assert all(r['checks'].values()),r['checks']
  print(json.dumps(dict(id=row['id'],family=a.family,smoke=a.smoke,checks=r.get('checks'))),flush=True)
if __name__=='__main__':main()
