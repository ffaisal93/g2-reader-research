"""Replay only the unchanged final solver on FIT counterfactual drafts."""
import argparse,hashlib,json,os
from systems.b152_repair_coverage.prepare import ROOT,HERE
from systems.b152_repair_coverage.normalize import variants
from systems.b138_state_aware_cascade.runner import Reader,atomic
from systems.b139_shared_prefix_controller.run import SOLVER,answer,extract_sections,combine_prompt,final_answer

def original_visual(r):
 stem=hashlib.sha256(r['id'].encode()).hexdigest();rec=json.loads((ROOT/'experiments/b140_broad_coverage_controller/evaluation'/r['family']/'records'/f'{stem}.json').read_text())
 if 'trace' in rec:return {v['stage']:v for v in rec['trace']}['prefix']['answer']
 return json.loads((ROOT/'experiments/b139_shared_prefix_controller/evaluation'/r['family']/'stages'/f'{stem}.json').read_text())['visual_raw']
def main():
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);a=p.parse_args();rank=int(os.environ.get('SLURM_PROCID','0'));rows=[r for r in map(json.loads,(HERE/'parents.jsonl').read_text().splitlines()) if r['family']==a.family];tasks=[]
 for r in rows:
  stem=r['family']+'_'+hashlib.sha256(r['id'].encode()).hexdigest();teacher=json.loads((HERE/'teacher'/f'{stem}.json').read_text())
  for k,v in enumerate(variants(r,teacher)):tasks.append((r,k,v))
 tasks=[v for n,v in enumerate(tasks) if n%8==rank];reader=None
 for r,k,v in tasks:
  uid=r['family']+'_'+hashlib.sha256(r['id'].encode()).hexdigest()+'_'+str(k);dest=HERE/'replay'/f'{uid}.json'
  if dest.exists():continue
  if reader is None:reader=Reader(a.family,a.model)
  draft=v['draft'].strip()
  if r['profile']=='fusion':
   sections=extract_sections(original_visual(r));sections['Answer']=draft;system='';user=combine_prompt(r['question'],sections,extract_sections(r['text']));cap=1000
  else:
   assert r['profile']=='full';system=SOLVER;user='Original question:\n'+r['question']+'\n\nDirect visual answer draft:\n'+draft+'\n\nGrounded evidence note:\n'+r['visual']+'\n\nTextual evidence note:\n'+r['text'];cap=512
  val,_,_=reader.generate(system,user,cap=cap);result=final_answer(val['answer']) if r['profile']=='fusion' else answer(val['answer']);atomic(dest,{'id':r['id'],'family':a.family,'variant_index':k,'type':v.get('type'),'draft':draft,'full_answer':result,'generation':val,'profile':r['profile'],'source_group_id':r['source_group_id'],'training_only':True,'original_final_solver_unchanged':True});print(json.dumps({'family':a.family,'id':r['id'],'variant':k}),flush=True)
if __name__=='__main__':main()
