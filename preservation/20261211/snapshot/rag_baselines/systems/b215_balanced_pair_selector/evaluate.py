"""Compare public prior and same-data trained selector without gold input."""
import argparse,json,os,time,contextlib
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText,AutoProcessor
from systems.b215_balanced_pair_selector.data import ROOT,HERE,SOURCE,BANK,SYSTEM,user
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--variant',required=True);p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);a=p.parse_args();rank=int(os.environ.get('SLURM_PROCID','0'));torch.cuda.set_device(0);processor=AutoProcessor.from_pretrained(a.model,local_files_only=True);base=AutoModelForImageTextToText.from_pretrained(a.model,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda');model=PeftModel.from_pretrained(base,a.adapter).eval();ids=[processor.tokenizer.encode(v,add_special_tokens=False) for v in ['A','B']];assert all(len(v)==1 for v in ids);ids=[v[0] for v in ids];source={r['id']:r for r in read(SOURCE/'splits/calibration/generation.jsonl')}
 for path in sorted((BANK/'states/calibration'/a.family).glob('*.json'))[rank::8]:
  basic=json.loads(path.read_text());cheap=json.loads((ROOT/'experiments/b209_calibrated_page_budget/records'/a.family/path.name).read_text());joint=basic['joint_answer'];g=cheap['arms']['selected'];cg=basic['stages']['ground']['answer'] if g.get('exact_role_input_reuse') else g['grounding'][0]['answer']
  for pool,full,ground in [('full',basic['reference_answer'].strip() or joint,basic['stages']['ground']['answer']),('cheap',g['answer'].strip() or joint,cg)]:
   dest=HERE/'calibration'/a.family/a.variant/pool/path.name
   if dest.exists():continue
   same=joint.strip()==full.strip();outputs={}
   for policy in ['public','adapter']:
    scores=[];gpu=0.;wall=0.
    for rev in [False,True]:
     if same:scores.append(0.);continue
     tick=time.perf_counter();prompt=processor.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=user(source[basic['id']],joint,full,ground,rev))],tokenize=False,add_generation_prompt=True,enable_thinking=False);x=processor(text=[prompt],return_tensors='pt',truncation=True,max_length=4096).to('cuda');start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);torch.cuda.synchronize();start.record()
     with torch.inference_mode(),(model.disable_adapter() if policy=='public' else contextlib.nullcontext()):logits=model(**x,use_cache=False,logits_to_keep=1).logits[0,-1,ids].float()
     end.record();torch.cuda.synchronize();gpu+=start.elapsed_time(end)/1000;wall+=time.perf_counter()-tick;delta=float(logits[1]-logits[0]);scores.append(-delta if rev else delta)
    score=float(np.mean(scores));assert np.isfinite(score);outputs[policy]=dict(score=score,choose_refinement=bool(score>0 and not same),gpu_seconds=gpu,response_seconds=wall)
   atomic(dest,dict(id=basic['id'],family=a.family,variant=a.variant,pool=pool,policies=outputs,identical_guard=same,online_teacher=False,gold_loaded=False,calibration_only=True,collection_timings_not_actual_pipeline_cost=True))
 print(json.dumps(dict(family=a.family,variant=a.variant,rank=rank,finished=True)),flush=True)
if __name__=='__main__':main()
