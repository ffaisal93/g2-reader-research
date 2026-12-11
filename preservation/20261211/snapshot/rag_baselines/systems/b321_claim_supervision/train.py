"""One fixed continuation, localized feedback versus matched gradient control."""
import argparse,hashlib,json,math,os,random,time
import torch
import torch.distributed as dist
import numpy as np
from peft import PeftModel,get_peft_model_state_dict,set_peft_model_state_dict
from systems.b321_claim_supervision.data import condition_root,PARENT
from systems.b321_claim_supervision.core import forward_losses
from systems.b292_trained_source_critic.core import forward,score
from systems.b278_pointwise_source_choice.run import prefix_only
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic

def main():
    from systems.b138_state_aware_cascade.runner import Reader,MODELS
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--condition',required=True,choices=['span','matched_control']);a=p.parse_args();global HERE;HERE=condition_root(a.condition);rank=int(os.environ.get('SLURM_PROCID',0));world=int(os.environ.get('SLURM_NTASKS',1));torch.cuda.set_device(0);torch.manual_seed(292)
    if world>1:dist.init_process_group('nccl',rank=rank,world_size=world)
    allrows=read(HERE/'data'/(a.family+'.jsonl'));rows=[r for r in allrows if r['split']=='fit'];reader=Reader(a.family,a.model);core=reader.model;targets=[n for n,m in core.named_modules() if '.language_model.layers.' in n and isinstance(m,torch.nn.Linear)];model=PeftModel.from_pretrained(core,str(PARENT/'training'/a.family/'adapter'),is_trainable=True);model.eval();head=torch.nn.Linear(int(reader.norm.weight.shape[0]),3,device='cuda',dtype=torch.float32);head.load_state_dict(torch.load(PARENT/'training'/a.family/'quality_head.pt',map_location='cpu',weights_only=True));claim_head=torch.nn.Linear(int(reader.norm.weight.shape[0]),1,device='cuda',dtype=torch.float32)
    priors=torch.tensor([sum(r['quality'][arm][k] for r in rows for arm in ['joint','text','refined','fusion'] if r['supervision_enabled'][arm])/sum(sum(r['supervision_enabled'].values()) for r in rows) for k in range(3)],device='cuda').clamp(.05,.95)
    with torch.no_grad():claim_head.weight.normal_(std=.01);claim_head.bias.zero_()
    lora=[v for v in model.parameters() if v.requires_grad];params=lora+list(head.parameters())+list(claim_head.parameters())
    for v in params:
        v.data=v.data.float()
        if world>1:dist.broadcast(v.data,0)
    assert all('lora_' in n for n,v in model.named_parameters() if v.requires_grad)
    optimizer=torch.optim.AdamW([dict(params=lora,lr=5e-5,weight_decay=0.),dict(params=list(head.parameters())+list(claim_head.parameters()),lr=1e-3,weight_decay=.01)]);folder=HERE/'training'/a.family;progress=folder/'progress.pt';begin=0;logs=[];batches=[]
    for epoch in [4]:
        order=list(rows);random.Random(292+17*epoch).shuffle(order);batches.extend((epoch,order[i:i+world]) for i in range(0,len(order),world))
    if progress.exists():
        saved=torch.load(progress,map_location='cpu',weights_only=False);set_peft_model_state_dict(model,saved['adapter']);head.load_state_dict(saved['head']);claim_head.load_state_dict(saved['claim_head']);optimizer.load_state_dict(saved['optimizer']);begin=saved['step'];logs=saved['logs'];torch.set_rng_state(saved['rng'][rank]['cpu']);torch.cuda.set_rng_state(saved['rng'][rank]['gpu']);del saved
    def prefix(row):
        with model.disable_adapter():return prefix_only(reader,VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'])[1]
    control=rows[0]
    if begin==0:
        with model.disable_adapter():actual=reader.generate(VISUAL_PRIORITY,'Question: '+control['question']+'\n\nRetrieved supporting text chunks:\n'+context(control['policy_chunks']),control['candidate_pages'],cap=512)[0]
        assert actual['answer']==control['answers']['joint'],'Disabled adapter altered base reader before training'
        state=prefix(control)
        captured={}
        def prehook(module,args):captured['h']=args[0].detach().float().cpu().numpy().copy()
        handle=head.register_forward_pre_hook(prehook)
        try:
            with torch.inference_mode():forward(reader,head,state,control['question'],control['answers']['joint'])
        finally:handle.remove()
        stem=hashlib.sha256(control['id'].encode()).hexdigest();meta=json.loads((PARENT/'features'/a.family/(stem+'.json')).read_text());expected=np.load(PARENT/'features'/a.family/(stem+'.npz'))['adapted'][meta['arm_indices']['joint']];assert np.array_equal(captured['h'],expected),'Loaded parent source state changed before continuation';del state
    if rank==0:atomic(folder/'CONFIG.json',dict(parent_context_epochs=4,additional_context_epochs=1,total_context_epochs=5,condition=a.condition,contexts=len(rows),steps=len(batches),rank=8,alpha=16,language_targets=targets,trainable_lora_parameters=sum(p.numel() for p in lora),head_parameters=sum(p.numel() for p in head.parameters()),claim_head_parameters=sum(p.numel() for p in claim_head.parameters()),quality_prior=priors.tolist(),prefix_base_frozen=True,base_reader_weights_not_updated=True,loss='Available tasks averaged equally, then mean over unique candidates and contexts. Control detaches auxiliary loss with identical global-gradient scaling.',new_module_head_lr=1e-3,lora_lr=5e-5,seed=292,disabled_root_byte_exact_at_initialization=True,parent_source_state_exact_at_initialization=True,no_extra_inference_calls_or_tokens=True))
    def checkpoint(step):
        state=dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state());rng=[None]*world
        if world>1:dist.all_gather_object(rng,state)
        else:rng=[state]
        if rank==0:
            folder.mkdir(parents=True,exist_ok=True);temp=progress.with_suffix('.tmp');torch.save(dict(adapter={k:v.detach().cpu() for k,v in get_peft_model_state_dict(model).items()},head={k:v.detach().cpu() for k,v in head.state_dict().items()},claim_head={k:v.detach().cpu() for k,v in claim_head.state_dict().items()},optimizer=optimizer.state_dict(),step=step,logs=logs,rng=rng),temp);os.replace(temp,progress);atomic(folder/'PROGRESS.json',dict(step=step,total_steps=len(batches),additional_context_epochs=1))
        if world>1:dist.barrier()
    for step,(epoch,batch) in enumerate(batches):
        if step<begin:continue
        stop=torch.tensor([int(time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-75)],device='cuda')
        if world>1:dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if stop.item():checkpoint(step);dist.destroy_process_group() if world>1 else None;return
        row=batch[rank%len(batch)];state=prefix(row);optimizer.zero_grad(set_to_none=True);arms=[arm for arm in ['joint','text','refined','fusion'] if row['supervision_enabled'][arm]];random.Random('critic292'+row['id']+str(epoch)).shuffle(arms);value=0.;global_value=0.;aux_value=0.;aux_arms=0
        for arm in arms:
            main,aux=forward_losses(reader,head,claim_head,state,row['question'],row['answers'][arm],row['quality'][arm],row['claim_supervision'][arm]);global_value+=float(main.detach())/len(arms);objective=main
            if aux is not None:objective=(main+(aux if a.condition=='span' else aux.detach()))/2;aux_value+=float(aux.detach())/len(arms);aux_arms+=1
            loss=objective/len(arms)*int(rank<len(batch));loss.backward();value+=float(loss.detach());del loss,main,aux,objective
        assert all(v.grad is None for v in core.parameters() if not v.requires_grad)
        flat=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).reshape(-1) for v in params])
        if world>1:dist.all_reduce(flat)
        flat.div_(len(batch));offset=0
        for v in params:v.grad=flat[offset:offset+v.numel()].view_as(v).clone();offset+=v.numel()
        assert torch.isfinite(flat).all(),'Nonfinite critic gradient';norm=float(torch.nn.utils.clip_grad_norm_(params,1.));optimizer.step();logs.append(dict(step=step+1,epoch=epoch+1,loss=value,global_BCE=global_value,claim_BCE=aux_value,auxiliary_candidates=aux_arms,gradient_norm=norm));print(json.dumps(logs[-1]),flush=True);del state,flat
        if (step+1)%4==0 or step+1==len(batches):checkpoint(step+1)
    if rank==0:
        with model.disable_adapter():actual=reader.generate(VISUAL_PRIORITY,'Question: '+control['question']+'\n\nRetrieved supporting text chunks:\n'+context(control['policy_chunks']),control['candidate_pages'],cap=512)[0]
        assert actual['answer']==control['answers']['joint'],'Critic adaptation changed disabled base reader';model.save_pretrained(folder/'adapter',safe_serialization=True);config=folder/'adapter/adapter_config.json';v=json.loads(config.read_text());v['base_model_name_or_path']=str(ROOT.parent/'models'/MODELS[a.family]);atomic(config,v);torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},folder/'quality_head.pt');torch.save({k:v.detach().cpu() for k,v in claim_head.state_dict().items()},folder/'claim_head_training_only.pt');atomic(folder/'TRAINING_COMPLETE.json',dict(parent_context_epochs=4,additional_context_epochs=1,total_context_epochs=5,condition=a.condition,steps=len(batches),contexts=len(rows),base_root_byte_exact_after_training=True,source_teacher_not_online=True,claim_head_not_used_by_deployment=True))
    if world>1:dist.barrier()
    # Reuse this allocation's loaded weights for the independent source check.
    # Each record checkpoints; a short read-only follow-up can finish a tail.
    import systems.b309_all_expert_source_critic.features as features
    features.HERE=HERE;features.loaded(reader,model,head,a.family,rank,world)
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
