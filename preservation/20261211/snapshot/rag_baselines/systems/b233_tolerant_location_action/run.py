"""FIT32: parser-only control and explicit ID-only LOCATE; no gold inputs."""
import argparse,hashlib,json,os,re,time
from systems.b216_identity_search.run import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,answer
HERE=ROOT/'experiments/b233_tolerant_location_action'
IDS_SYSTEM='Identify which supplied page images contain evidence needed to answer the original question. Return only a comma-separated list of their exact supplied IDs, such as image_1, image_3. Preserve the original question scope and include every page needed for every requested part. Do not answer the question or describe the pages. If no supplied image contains relevant evidence, return NONE.'
def parse(text,available):
 found={int(v) for v in re.findall(r'\bimage\s*[_#-]?\s*([1-5])\b',text,re.I)}
 return [p for p in available if int(p.rsplit('_',1)[-1]) in found]
def main():
 from systems.b138_state_aware_cascade.runner import Reader
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();ids={json.loads(p.read_text())['id'] for p in (ROOT/'experiments/b183_joint_cheap_control/records'/a.family).glob('*.json')};rows=[r for r in read(SOURCE/'splits/fit/generation.jsonl') if r['id'] in ids];assert len(rows)==32;reader=None
 for row in sorted(rows,key=lambda r:r['id'])[a.shard_index::a.num_shards]:
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
  name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name;old=json.loads((ROOT/'experiments/b216_identity_search/records'/a.family/name).read_text());full=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/fit'/a.family/name).read_text());value=json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'],family=a.family,arms={},joint_answer=full['joint_answer'],focused_answer=full['reference_answer'],identity_control=old['arms']['direct_locate']['answer'],training_only=True,confirmation_used=False)
  for arm in ['parser_only','ids_only']:
   if arm in value['arms']:continue
   if arm=='parser_only':locate=old['location']
   else:
    if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
    locate=reader.generate(IDS_SYSTEM,'Original question: '+row['question']+'\nEvidence request: '+row['question'],row['candidate_pages'],192)[0]
   selected=parse(locate['answer'],[p['id'] for p in row['candidate_pages']]) or [p['id'] for p in row['candidate_pages']];result=dict(location=locate,selected_pages=selected,parser='image + optional space/underscore/hyphen/# + supplied1..5 ID; no page/figure mapping',none_fallback_unchanged_all_pages=True)
   if set(selected)==set(old['selected_pages']):result.update(answer=old['arms']['direct_locate']['answer'],exact_ground_solver_reuse=True,reused_from='b216_identity_search')
   elif set(selected)==set(full['selected_pages']):result.update(answer=full['reference_answer'],exact_ground_solver_reuse=True,reused_from='b194_joint_reuse_value')
   elif arm=='ids_only' and set(selected)==set(value['arms']['parser_only']['selected_pages']):result.update(answer=value['arms']['parser_only']['answer'],exact_ground_solver_reuse=True,reused_from='parser_only')
   else:
    if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
    ground=reader.generate(PROMPTS['ground'],'Question: '+row['question'],[p for p in row['candidate_pages'] if p['id'] in selected],320)[0];solver=reader.generate(BASE_SYSTEM,'Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+full['joint_answer']+'\n\nGrounded visual evidence note:\n'+ground['answer'],cap=512)[0];result.update(answer=answer(solver['answer']).strip() or full['joint_answer'],ground=ground,solver=solver,ground_solver_prompts_unchanged=True)
   value['arms'][arm]=result;atomic(dest,value)
  print(json.dumps(dict(id=row['id'],family=a.family,finished=True)),flush=True)
if __name__=='__main__':main()
