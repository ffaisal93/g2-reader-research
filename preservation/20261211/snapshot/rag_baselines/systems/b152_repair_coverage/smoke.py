"""FIT-only adapter reload and literal base-module restoration check."""
import hashlib,json,os
from systems.b151_evidence_value_policy.reader import ValueReader
from systems.b152_repair_coverage.prepare import ROOT,HERE
from systems.b138_state_aware_cascade.runner import atomic

def main():
 rank=int(os.environ.get('SLURM_PROCID','0'));family=['q3','q35','gemma4_e4b'][rank%3];rows=[r for r in map(json.loads,(ROOT/'experiments/b151_evidence_value_policy/data'/f'{family}.jsonl').read_text().splitlines()) if r['cascade_split']=='fit' and r['draft'].strip()];r=rows[rank//3];model=ROOT/'../models'/{'q3':'Qwen-Qwen3-VL-2B-Instruct','q35':'Qwen-Qwen3.5-2B','gemma4_e4b':'google-gemma-4-E4B-it'}[family];reader=ValueReader(family,str(model),str(ROOT/'experiments/b151_evidence_value_policy/checkpoints'/family/'adapter'));source=next(v for v in map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()) if v['id']==r['id']);before=reader.generate('','Question: '+r['question'],source['candidate_pages'],cap=16)[0]['answer'];value=reader.decide(r['question'],r['draft'],r['visual'],r['text']);assert reader._policy_active is False;assert all(getattr(parent,name) is base for parent,name,adapter,base in reader.swaps);after=reader.generate('','Question: '+r['question'],source['candidate_pages'],cap=16)[0]['answer'];assert before==after,'Policy changed reading output';atomic(HERE/'reload_smoke'/f'{rank}.json',{'rank':rank,'family':family,'id':r['id'],'success':True,'base_visual_answer_identity':True,'original_linear_modules_restored':True,'policy':value,'fit_only':True});print(json.dumps({'rank':rank,'family':family,'success':True}),flush=True)
if __name__=='__main__':main()
