"""One-epoch shared149M semantic page classifier; no generated answer targets."""
import argparse,json,os,random,time
from pathlib import Path
import torch
import torch.distributed as dist
import numpy as np
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from systems.b206_page_relevance_encoder.data import ROOT,read
HERE=ROOT/'experiments/b212_model_conditioned_page_heads'

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);a=p.parse_args();rank=int(os.environ.get('SLURM_PROCID','0'));world=int(os.environ.get('SLURM_NTASKS','1'));torch.cuda.set_device(0);torch.manual_seed(206)
    if world>1:dist.init_process_group('nccl',rank=rank,world_size=world)
    data=read(HERE/'data/fit.jsonl');assert len(data)==5120;tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True);dest=HERE/'checkpoint'
    model=AutoModelForSequenceClassification.from_pretrained(dest if dest.exists() else a.model,num_labels=4,torch_dtype=torch.float32,attn_implementation='sdpa',local_files_only=True).to('cuda')
    hyper=dict(epoch=1,seed=206,encoder_lr=2e-5,classifier_lr=1e-3,weight_decay=.01,max_tokens=2048,world=world,shared_families=True,family_specific_heads=True,loss='Unweighted binary page-inclusion CE using one separate two-logit readout per family')
    if not dest.exists():
        random.Random(206).shuffle(data);batches=[data[i:i+world] for i in range(0,len(data),world)]
        enc=[p for n,p in model.named_parameters() if not n.startswith('classifier.')];head=[p for n,p in model.named_parameters() if n.startswith('classifier.')];assert head
        opt=torch.optim.AdamW([dict(params=enc,lr=hyper['encoder_lr']),dict(params=head,lr=hyper['classifier_lr'])],weight_decay=.01);params=list(model.parameters());progress=HERE/'progress.pt';completed=0;log=[]
        if progress.exists():
            s=torch.load(progress,map_location='cpu',weights_only=False);assert s['hyper']==hyper;model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);completed=s['step'];log=s['log'];torch.set_rng_state(s['rng'][rank]['cpu']);torch.cuda.set_rng_state(s['rng'][rank]['gpu']);del s
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.train();tick=time.perf_counter()
        for step,batch in enumerate(batches):
            if step<completed:continue
            row=batch[rank] if rank<len(batch) else batch[0];valid=rank<len(batch);x=tokenizer(row['text'],return_tensors='pt',truncation=True,max_length=2048).to('cuda');label=torch.tensor([row['label']],device='cuda');opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=torch.nn.functional.cross_entropy(model(**x).logits.float()[:,(0 if row['family']=='q3' else 2):(2 if row['family']=='q3' else 4)],label)*int(valid)
            loss.backward();totals=torch.tensor([int(valid),float(loss.detach())],device='cuda')
            if world>1:dist.all_reduce(totals)
            flat=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
            if world>1:dist.all_reduce(flat)
            flat.div_(max(1.,float(totals[0])));offset=0
            for p in params:p.grad=flat[offset:offset+p.numel()].view_as(p).clone();offset+=p.numel()
            assert torch.isfinite(flat).all();norm=float(torch.nn.utils.clip_grad_norm_(params,1.));opt.step();del flat,x,loss
            log.append(dict(step=step+1,loss=float(totals[1]/totals[0].clamp_min(1)),gradient_norm=norm,elapsed=time.perf_counter()-tick))
            if rank==0 and ((step+1)%10==0 or step==0):print(json.dumps(log[-1]),flush=True)
            if (step+1)%128==0 or step+1==len(batches):
                rng=dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state());states=[None]*world
                if world>1:dist.all_gather_object(states,rng)
                else:states=[rng]
                if rank==0:
                    tmp=progress.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step+1,hyper=hyper,rng=states,log=log),tmp);os.replace(tmp,progress)
                if world>1:dist.barrier()
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-150:
                if world>1:dist.barrier();dist.destroy_process_group()
                return
        model.eval();model.gradient_checkpointing_disable();opt.zero_grad(set_to_none=True);del opt
        if rank==0:
            staging=HERE/'checkpoint.incomplete';model.save_pretrained(staging,safe_serialization=True);tokenizer.save_pretrained(staging);(staging/'TRAINING_RESULT.json').write_text(json.dumps(dict(hyper=hyper,examples=5120,questions_per_family=512,confirmation_used=False,log=log),indent=2)+'\n');os.replace(staging,dest)
        if world>1:dist.barrier()
    model.eval();cal=read(HERE/'data/calibration.jsonl')
    for row in cal[rank::world]:
        import hashlib
        path=HERE/'calibration'/row['family']/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')
        if path.exists():continue
        tick=time.perf_counter();x=tokenizer(row['inputs'],return_tensors='pt',padding=True,truncation=True,max_length=2048).to('cuda');start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);torch.cuda.synchronize();start.record()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):logits=model(**x).logits.float(); offset=0 if row['family']=='q3' else 2; prob=torch.softmax(logits[:,offset:offset+2],-1)[:,1]
        end.record();torch.cuda.synchronize();gpu=start.elapsed_time(end)/1000;prob=prob.cpu().numpy();bits=prob>=.5
        if not bits.any():bits[prob.argmax()]=True
        mask=int(sum(int(v)<<i for i,v in enumerate(bits)));confidence=float(np.min(np.where(bits,prob,1-prob)))
        path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(dict(id=row['id'],family=row['family'],probabilities=prob.tolist(),prediction=mask,truth=row['truth_mask'],confidence=confidence,encoder_gpu_seconds=gpu,encoder_response_seconds=time.perf_counter()-tick,cold_collection_time_not_actual_cascade_cost=True,confirmation_used=False))+'\n');tmp.replace(path)
    if world>1:dist.barrier();dist.destroy_process_group()

if __name__=='__main__':main()
