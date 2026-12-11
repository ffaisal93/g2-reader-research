"""Matched public-prior and one-epoch adapter comparison on CAL only."""
import argparse,contextlib,hashlib,json,os,time
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForMultimodalLM,AutoProcessor
from systems.b200_instruct_comparison.data import HERE,BANK,SOURCE,KEYS,SYSTEM,user,rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--adapter',required=True);a=p.parse_args();rank=int(os.environ.get('SLURM_PROCID','0'));torch.cuda.set_device(0)
    processor=AutoProcessor.from_pretrained(a.model,local_files_only=True);base=AutoModelForMultimodalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda');model=PeftModel.from_pretrained(base,a.adapter).eval()
    ids=[processor.tokenizer.encode(v,add_special_tokens=False) for v in ['A','B']];assert all(len(v)==1 for v in ids);ids=[v[0] for v in ids]
    source={r['id']:r for r in rows(SOURCE/'splits/calibration/generation.jsonl')};mapping=json.loads((BANK/'teacher/MAP.json').read_text())
    paths=sorted((BANK/'states/calibration'/a.family).glob('*.json'))
    for path in paths[rank::8]:
        dest=HERE/'calibration'/a.family/path.name
        if dest.exists():continue
        r=json.loads(path.read_text());joint=r['joint_answer'];full=r['reference_answer'];outputs={}
        same=joint.strip()==full.strip() or not full.strip()
        for policy in ['public','adapter']:
            scores=[];cost=0.;wall=0.
            for reverse in [False,True]:
                if same:scores.append(0.);continue
                messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user(source[r['id']],joint,full,reverse))]
                prompt=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                tick=time.perf_counter();x=processor(text=[prompt],return_tensors='pt',truncation=True,max_length=4096).to('cuda');start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);torch.cuda.synchronize();start.record()
                with torch.inference_mode(),(model.disable_adapter() if policy=='public' else contextlib.nullcontext()):
                    logits=model(**x,use_cache=False).logits[0,-1,ids].float()
                end.record();torch.cuda.synchronize();cost+=start.elapsed_time(end)/1000;wall+=time.perf_counter()-tick;delta=float(logits[1]-logits[0]);scores.append(-delta if reverse else delta)
            outputs[policy]=dict(score=float(np.mean(scores)),choose_full=bool(np.mean(scores)>0 and not same),generation_gpu_seconds=cost,response_seconds=wall)
        g=[]
        for arm in ['joint','full']:
            uid=mapping['calibration::'+a.family+'::'+arm+'::'+r['id']];grade=json.loads((BANK/'teacher/primary'/(uid+'.json')).read_text())['judge'];g.append([int(grade[k]) for k in KEYS])
        if not full.strip():g[1]=g[0]
        dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(dict(id=r['id'],family=a.family,grades=g,policies=outputs,identical_guard=same,thinking=False,confirmation_used=False,cold_collection_timing_not_cascade_cost_proof=True))+'\n');tmp.replace(dest)
    print(json.dumps(dict(family=a.family,rank=rank,finished=True)))

if __name__=='__main__':main()
