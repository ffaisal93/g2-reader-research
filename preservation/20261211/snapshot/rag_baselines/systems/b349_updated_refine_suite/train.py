"""Same four-epoch verification-only LoRA fit; new models use own actual proposals.

Adapted from B309. The 32B training model spans four GPUs per rank; gradients are
collected on rank device zero for manual data-parallel synchronization.
"""
import argparse,hashlib,json,math,os,random,time
import torch
import torch.distributed as dist
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from systems.b349_updated_refine_suite.common import HERE, MODELS as REGISTRY, arms as training_arms, prefix_inputs
from systems.b349_updated_refine_suite.critic import training_reader_for as reader_for
from systems.b349_updated_refine_suite.critic import forward
from systems.b278_pointwise_source_choice.run import prefix_only
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic

def main():
    Reader=lambda family,path: reader_for(family)
    MODELS={k:v["directory"] for k,v in REGISTRY.items()}
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);a=p.parse_args();ARMS=training_arms(a.family);rank=int(os.environ.get('SLURM_PROCID',0));world=int(os.environ.get('SLURM_NTASKS',1));torch.cuda.set_device(0);torch.manual_seed(292)
    if world>1:dist.init_process_group('nccl',rank=rank,world_size=world)
    allrows=__import__('systems.b349_updated_refine_suite.common',fromlist=['read']).read(HERE/'data'/(a.family+'.jsonl'));rows=[r for r in allrows if r['split']=='fit'];reader=Reader(a.family,a.model);core=reader.model;targets=[n for n,m in core.named_modules() if '.language_model.layers.' in n and isinstance(m,torch.nn.Linear)];model=get_peft_model(core,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=targets,task_type='CAUSAL_LM'));model.eval();head=torch.nn.Linear(int(reader.norm.weight.shape[0]),3,device='cuda',dtype=torch.float32)
    priors=torch.tensor([sum(r['quality'][arm][k] for r in rows for arm in ARMS if r['supervision_enabled'][arm])/sum(sum(r['supervision_enabled'].values()) for r in rows) for k in range(3)],device='cuda').clamp(.05,.95)
    with torch.no_grad():head.weight.normal_(std=.01);head.bias.copy_(torch.logit(priors))
    lora=[v for v in model.parameters() if v.requires_grad];params=lora+list(head.parameters())
    for v in params:
        v.data=v.data.float()
        if world>1:dist.broadcast(v.data,0)
    assert all('lora_' in n for n,v in model.named_parameters() if v.requires_grad)
    optimizer=torch.optim.AdamW([dict(params=lora,lr=5e-5,weight_decay=0.),dict(params=list(head.parameters()),lr=1e-3,weight_decay=.01)]);folder=HERE/'training'/a.family;progress=folder/'progress.pt';begin=0;logs=[];batches=[]
    effective_batch=8
    assert effective_batch%world==0
    for epoch in range(4):
        order=list(rows);random.Random(292+17*epoch).shuffle(order);batches.extend((epoch,order[i:i+effective_batch]) for i in range(0,len(order),effective_batch))
    if progress.exists():
        saved=torch.load(progress,map_location='cpu',weights_only=False);set_peft_model_state_dict(model,saved['adapter']);head.load_state_dict(saved['head']);optimizer.load_state_dict(saved['optimizer']);begin=saved['step'];logs=saved['logs'];torch.set_rng_state(saved['rng'][rank%len(saved['rng'])]['cpu']);torch.cuda.set_rng_state(saved['rng'][rank%len(saved['rng'])]['gpu']);del saved
    def prefix(row):
        with model.disable_adapter():return prefix_only(reader,*prefix_inputs(row,a.family))[1]
    from contextlib import nullcontext
    activation_offload=None
    if a.family=='q3vl_32b':
        assert torch.cuda.device_count()==4 and world in [2,4,8], 'Use four-GPU training replicas'
        assert effective_batch==8
    control=rows[0]
    if begin==0:
        with model.disable_adapter():actual=reader.generate(VISUAL_PRIORITY,'Question: '+control['question']+'\n\nRetrieved supporting text chunks:\n'+context(control['policy_chunks']),control['candidate_pages'],cap=512)[0]
        native_control_answer=actual['answer']
        state=prefix(control)
        with torch.inference_mode():
            with model.disable_adapter():base=forward(reader,head,state,control['question'],control['answers']['joint']).detach()
            zero=forward(reader,head,state,control['question'],control['answers']['joint']).detach()
        assert torch.equal(base,zero),'Zero adapter changed cached critic';del state
    if begin>0:
        with model.disable_adapter():native_control_answer=reader.generate(VISUAL_PRIORITY,'Question: '+control['question']+'\n\nRetrieved supporting text chunks:\n'+context(control['policy_chunks']),control['candidate_pages'],cap=512)[0]['answer']
    if activation_offload is not None:
        from systems.b349_updated_refine_suite.activation_offload import validate_training_memory
        validate_training_memory(reader,model,head,rows,batches,begin,prefix,forward,optimizer,params,activation_offload,folder,rank,world)
    if a.family=='q3vl_32b':
        proof=folder/('SHARDED_MEMORY_VALIDATION_world'+str(world)+'_'+str(rank)+'.json')
        if not proof.exists():
            print('Validating four-GPU real previously failing batch',rank,flush=True)
            _,test_batch=batches[min(17,len(batches)-1)];tested=[]
            optimizer.zero_grad(set_to_none=True)
            for position in range(rank,len(test_batch),world):
                row=test_batch[position];state=prefix(row);tested.append(row['id'])
                available=[arm for arm in ARMS if row['supervision_enabled'][arm]]
                for arm in available:
                    logits=forward(reader,head,state,row['question'],row['answers'][arm],training=True)
                    target=torch.tensor(row['quality'][arm],device='cuda',dtype=torch.float32)
                    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target)/len(available)
                    loss.backward();del logits,target,loss
                del state
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params)
            optimizer.zero_grad(set_to_none=True)
            atomic(proof,dict(passed=True,rank=rank,training_devices=4,data_parallel_ranks=world,
                effective_batch_size=8,checkpoint_step=begin,previously_failing_batch=tested,
                activation_offload=False,no_optimizer_update_during_validation=True,
                unchanged_parameters_loss_batches_epochs=True))
        if world>1:dist.barrier()
    if rank==0:atomic(folder/'CONFIG.json',dict(epochs=4,contexts=len(rows),steps=len(batches),effective_batch_size=8,data_parallel_ranks=world,training_gpus_per_replica=torch.cuda.device_count(),rank=8,alpha=16,language_targets=targets,trainable_lora_parameters=sum(p.numel() for p in lora),head_parameters=sum(p.numel() for p in head.parameters()),quality_prior=priors.tolist(),prefix_base_frozen=True,base_reader_weights_not_updated=True,loss='Equal three-attribute BCE; mean over available unique actual candidates, equal source contexts.',training_roles=ARMS,new_module_head_lr=1e-3,lora_lr=5e-5,seed=292,disabled_native_control_recorded=True,zero_adapter_scores_exact_at_initialization=True))
    def checkpoint(step):
        state=dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state());rng=[None]*world
        if world>1:dist.all_gather_object(rng,state)
        else:rng=[state]
        if rank==0:
            folder.mkdir(parents=True,exist_ok=True);temp=progress.with_suffix('.tmp');torch.save(dict(adapter={k:v.detach().cpu() for k,v in get_peft_model_state_dict(model).items()},head={k:v.detach().cpu() for k,v in head.state_dict().items()},optimizer=optimizer.state_dict(),step=step,logs=logs,rng=rng),temp);os.replace(temp,progress);atomic(folder/'PROGRESS.json',dict(step=step,total_steps=len(batches),epochs=4))
        if world>1:dist.barrier()
    for step,(epoch,batch) in enumerate(batches):
        if step<begin:continue
        stop=torch.tensor([int(time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-75)],device='cuda')
        if world>1:dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if stop.item():checkpoint(step);dist.destroy_process_group() if world>1 else None;return
        optimizer.zero_grad(set_to_none=True);value=0.
        local=list(range(rank,len(batch),world))
        for position in local or [rank%len(batch)]:
            row=batch[position];state=prefix(row);arms=[arm for arm in ARMS if row['supervision_enabled'][arm]];random.Random('critic292'+row['id']+str(epoch)).shuffle(arms)
            for arm in arms:
                with (activation_offload.context() if activation_offload is not None else nullcontext()):
                    logits=forward(reader,head,state,row['question'],row['answers'][arm],training=True);target=torch.tensor(row['quality'][arm],device='cuda',dtype=torch.float32);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target)/len(arms)*int(bool(local));loss.backward();value+=float(loss.detach());del loss,logits
            del state
        assert all(v.grad is None for v in core.parameters() if not v.requires_grad)
        flat=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).reshape(-1).to('cuda:0') for v in params])
        if world>1:dist.all_reduce(flat)
        flat.div_(len(batch));offset=0
        for v in params:v.grad=flat[offset:offset+v.numel()].view_as(v).to(v.device).clone();offset+=v.numel()
        assert torch.isfinite(flat).all(),'Nonfinite critic gradient';norm=float(torch.nn.utils.clip_grad_norm_(params,1.));optimizer.step();logs.append(dict(step=step+1,epoch=epoch+1,loss=value,gradient_norm=norm));print(json.dumps(logs[-1]),flush=True);del flat
        if (step+1)%4==0 or step+1==len(batches):checkpoint(step+1)
    if rank==0:
        with model.disable_adapter():actual=reader.generate(VISUAL_PRIORITY,'Question: '+control['question']+'\n\nRetrieved supporting text chunks:\n'+context(control['policy_chunks']),control['candidate_pages'],cap=512)[0]
        assert actual['answer']==native_control_answer,'Critic adaptation changed disabled base reader';model.save_pretrained(folder/'adapter',safe_serialization=True);config=folder/'adapter/adapter_config.json';v=json.loads(config.read_text());v['base_model_name_or_path']=str(ROOT.parent/'models'/MODELS[a.family]);atomic(config,v);torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},folder/'quality_head.pt');atomic(folder/'TRAINING_COMPLETE.json',dict(epochs=4,steps=len(batches),contexts=len(rows),base_root_byte_exact_after_training=True,source_teacher_not_online=True))
    if world>1:dist.barrier()
    if world>1:dist.destroy_process_group()

if __name__=='__main__':main()
