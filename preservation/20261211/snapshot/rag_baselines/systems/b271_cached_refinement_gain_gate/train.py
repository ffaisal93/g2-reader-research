"""One epoch, all native FIT questions; gradients only on the cached query."""
import argparse, hashlib, json, os, random, time
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from systems.b271_cached_refinement_gain_gate.data import HERE
from systems.b271_cached_refinement_gain_gate.core import inputs
from systems.b268_dual_verified_cached_solver.train import forced
from systems.b175_cached_value_prompt.core import ab_ids
from systems.b156_native_source_clean_policy.native import read, atomic

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);args=p.parse_args();rank=int(os.environ.get('SLURM_PROCID',0));world=int(os.environ.get('SLURM_NTASKS',1));torch.cuda.set_device(0);torch.manual_seed(271)
    if world>1:dist.init_process_group('nccl',rank=rank,world_size=world)
    rows=[r for r in read(HERE/'data'/(args.family+'.jsonl')) if r['split']=='fit'];assert len(rows)==512;reader=Reader(args.family,args.model);core=reader.model;targets=[n for n,m in core.named_modules() if '.language_model.layers.' in n and isinstance(m,torch.nn.Linear)];model=get_peft_model(core,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=targets,task_type='CAUSAL_LM'));model.eval();params=[v for v in model.parameters() if v.requires_grad]
    for value in params:value.data=value.data.float()
    counts={k:sum(r['action']==k for r in rows) for k in [0,1]};assert min(counts.values())>0;weights={k:len(rows)/(2*counts[k]) for k in counts};opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0.);folder=HERE/'training'/args.family;progress=folder/'progress.pt';begin=0;logs=[];ids=ab_ids(reader)
    if progress.exists():
        saved=torch.load(progress,map_location='cpu',weights_only=False);set_peft_model_state_dict(model,saved['adapter']);opt.load_state_dict(saved['optimizer']);begin=saved['step'];logs=saved['logs'];torch.set_rng_state(saved['rng'][rank]['cpu']);torch.cuda.set_rng_state(saved['rng'][rank]['gpu']);del saved
    if rank==0:atomic(folder/'CONFIG.json',dict(epochs=1,fit=512,rank=8,alpha=16,lr=5e-5,seed=271,class_counts=counts,class_weights=weights,target_modules=targets,no_generation_loss=True,no_answer_rewriting=True,actual_fixed_operator_gain_labels=True,base_prefix_frozen=True,query_only_gradients=True,calibration_never_updates_weights=True))
    def checkpoint(step):
        rng=dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state());states=[None]*world
        if world>1:dist.all_gather_object(states,rng)
        else:states=[rng]
        if rank==0:
            folder.mkdir(parents=True,exist_ok=True);temp=progress.with_suffix('.tmp');torch.save(dict(adapter={k:v.detach().cpu() for k,v in get_peft_model_state_dict(model).items()},optimizer=opt.state_dict(),step=step,logs=logs,rng=states),temp);os.replace(temp,progress);atomic(folder/'PROGRESS.json',dict(step=step,total_steps=(len(rows)+world-1)//world))
        if world>1:dist.barrier()
    random.Random(271).shuffle(rows);batches=[rows[i:i+world] for i in range(0,len(rows),world)];start=time.perf_counter()
    for step,batch in enumerate(batches):
        if step<begin:continue
        stop=torch.tensor([int(time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-100)],device='cuda')
        if world>1:dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if stop.item():checkpoint(step);dist.destroy_process_group() if world>1 else None;return
        row=batch[rank%len(batch)];user='Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks'])
        with model.disable_adapter():state=forced(reader,row,VISUAL_PRIORITY,user)
        opt.zero_grad(set_to_none=True);x=inputs(reader,state,row['question'],row['ground'],train=True);out=core(**x,return_dict=True);logits=out.logits[0,-1,ids].float();loss=torch.nn.functional.cross_entropy(logits[None],torch.tensor([row['action']],device='cuda'))*weights[row['action']]*int(rank<len(batch));loss.backward();flat=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).reshape(-1) for v in params])
        if world>1:dist.all_reduce(flat)
        flat.div_(world);offset=0
        for value in params:value.grad=flat[offset:offset+value.numel()].view_as(value).clone();offset+=value.numel()
        assert torch.isfinite(flat).all();norm=float(torch.nn.utils.clip_grad_norm_(params,1.));opt.step();logs.append(dict(step=step+1,loss=float(loss.detach()),gradient_norm=norm,elapsed=time.perf_counter()-start));print(str(logs[-1]),flush=True);del state,x,out,logits,loss,flat
        if (step+1)%8==0 or step+1==len(batches):checkpoint(step+1)
    if rank==0 and not (folder/'TRAINING_COMPLETE.json').exists():model.save_pretrained(folder/'adapter',safe_serialization=True);atomic(folder/'TRAINING_COMPLETE.json',dict(epochs=1,steps=len(batches),logs=logs))
    if world>1:dist.barrier();dist.destroy_process_group()

if __name__=='__main__':main()
