"""One epoch of bidirectional soft-utility supervision; base prefix frozen."""
import argparse,hashlib,json,os,random,time
import torch
import torch.distributed as dist
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from systems.b279_order_balanced_source_selector.data import HERE
from systems.b276_unanchored_cached_choice.run import QUERY,score as frozen_score,HERE as CONTROL
from systems.b278_pointwise_source_choice.run import prefix_only
from systems.b277_cached_source_fusion.run import prepared
from systems.b175_cached_value_prompt.core import recurrent_assignment,ab_ids
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic

def main():
    from systems.b138_state_aware_cascade.runner import Reader,MODELS
    from systems.b183_joint_cheap_control.run import BASE
    from systems.b139_shared_prefix_controller.run import context
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);args=p.parse_args();rank=int(os.environ.get('SLURM_PROCID',0));world=int(os.environ.get('SLURM_NTASKS',1));torch.cuda.set_device(0);torch.manual_seed(279)
    if world>1:dist.init_process_group('nccl',rank=rank,world_size=world)
    rows=[r for r in read(HERE/'data'/(args.family+'.jsonl')) if r['split']=='fit'];reader=Reader(args.family,args.model);core=reader.model;targets=[n for n,m in core.named_modules() if '.language_model.layers.' in n and isinstance(m,torch.nn.Linear)];model=get_peft_model(core,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',target_modules=targets,task_type='CAUSAL_LM'));model.eval();params=[v for v in model.parameters() if v.requires_grad];assert params and all('lora_' in n for n,v in model.named_parameters() if v.requires_grad)
    for v in params:
        v.data=v.data.float()
        if world>1:dist.broadcast(v.data,0)
    optimizer=torch.optim.AdamW(params,lr=5e-5,weight_decay=0.);folder=HERE/'training'/args.family;progress=folder/'progress.pt';begin=0;logs=[];ids=ab_ids(reader)
    if progress.exists():
        saved=torch.load(progress,map_location='cpu',weights_only=False);set_peft_model_state_dict(model,saved['adapter']);optimizer.load_state_dict(saved['optimizer']);begin=saved['step'];logs=saved['logs'];torch.set_rng_state(saved['rng'][rank]['cpu']);torch.cuda.set_rng_state(saved['rng'][rank]['gpu']);del saved
    def prefix(row):
        with model.disable_adapter():return prefix_only(reader,BASE,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'])[1]
    control=next(r for r in rows if r['native']);state=prefix(control);name=hashlib.sha256(control['id'].encode()).hexdigest()+'.json';expected=json.loads((CONTROL/'records'/args.family/name).read_text())['decisions']['source_only']['joint_first']['ab_logits']
    with model.disable_adapter():value=frozen_score(reader,state,control['question'],control['answers']['joint'],control['answers']['text'])
    assert value['ab_logits']==expected,('Disabled adapter changed source-prefill control',args.family,value['ab_logits'],expected)
    if begin==0:
        x,_=prepared(reader,state,QUERY.format(question=control['question'],a=control['answers']['joint'],b=control['answers']['text']))
        with torch.no_grad():zero=core(**x,return_dict=True).logits[0,-1,ids].float().cpu().tolist()
        assert zero==expected,('Zero adapter changed query',args.family,zero,expected);del x
    del state
    if rank==0:atomic(folder/'CONFIG.json',dict(epochs=1,native_fit=sum(r['native'] for r in rows),human_chart_pairs=sum(not r['native'] for r in rows),rank=8,alpha=16,learning_rate=5e-5,seed=279,target_modules=targets,trainable_parameters=sum(v.numel() for v in params),soft_target='(1+mean_quality_B-mean_quality_A)/2',both_orders_per_context=True,source_prefix_adapter_disabled=True,query_only_gradients=True,no_generation_loss=True,no_check_weight_updates=True,disabled_adapter_control_exact=True,zero_adapter_query_exact_at_initialization=True))
    def checkpoint(step):
        rng=dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state());states=[None]*world
        if world>1:dist.all_gather_object(states,rng)
        else:states=[rng]
        if rank==0:
            folder.mkdir(parents=True,exist_ok=True);temp=progress.with_suffix('.tmp');torch.save(dict(adapter={k:v.detach().cpu() for k,v in get_peft_model_state_dict(model).items()},optimizer=optimizer.state_dict(),step=step,logs=logs,rng=states),temp);os.replace(temp,progress);atomic(folder/'PROGRESS.json',dict(step=step,total_steps=(len(rows)+world-1)//world))
        if world>1:dist.barrier()
    random.Random(279).shuffle(rows);batches=[rows[i:i+world] for i in range(0,len(rows),world)];start=time.perf_counter()
    for step,batch in enumerate(batches):
        if step<begin:continue
        stop=torch.tensor([int(time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-70)],device='cuda')
        if world>1:dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if stop.item():checkpoint(step);dist.destroy_process_group() if world>1 else None;return
        row=batch[rank%len(batch)];state=prefix(row);optimizer.zero_grad(set_to_none=True);loss_total=0.
        for first,second in [('joint','text'),('text','joint')]:
            x,_=prepared(reader,state,QUERY.format(question=row['question'],a=row['answers'][first],b=row['answers'][second]))
            if args.family=='q35':recurrent_assignment(x['past_key_values'])
            out=core(**x,return_dict=True);logits=out.logits[0,-1,ids].float();delta=(sum(row['quality'][second])-sum(row['quality'][first]))/3;target=torch.tensor([(1-delta)/2,(1+delta)/2],device='cuda');loss=-(target*torch.log_softmax(logits,-1)).sum()*.5*int(rank<len(batch));loss.backward();loss_total+=float(loss.detach());del x,out,logits,loss
        assert all(p.grad is None for p in core.parameters() if not p.requires_grad)
        flat=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).reshape(-1) for v in params])
        if world>1:dist.all_reduce(flat)
        flat.div_(len(batch));offset=0
        for v in params:v.grad=flat[offset:offset+v.numel()].view_as(v).clone();offset+=v.numel()
        assert torch.isfinite(flat).all();norm=float(torch.nn.utils.clip_grad_norm_(params,1.));optimizer.step();logs.append(dict(step=step+1,loss=loss_total,gradient_norm=norm,elapsed=time.perf_counter()-start));print(json.dumps(logs[-1]),flush=True);del state,flat
        if (step+1)%2==0 or step+1==len(batches):checkpoint(step+1)
    if rank==0:
        # Actual unchanged greedy output, not only a teacher-forced prefix check.
        with model.disable_adapter():value=reader.generate(BASE,'Question: '+control['question']+'\n\nRetrieved supporting text chunks:\n'+context(control['policy_chunks']),control['candidate_pages'],cap=512)[0]
        assert value['answer']==control['answers']['joint'],'Selector training changed base root'
        model.save_pretrained(folder/'adapter',safe_serialization=True);config=folder/'adapter/adapter_config.json';v=json.loads(config.read_text());v['base_model_name_or_path']=str(ROOT.parent/'models'/MODELS[args.family]);atomic(config,v);atomic(folder/'TRAINING_COMPLETE.json',dict(epochs=1,steps=len(batches),contexts=len(rows),query_examples=2*len(rows),base_greedy_root_byte_exact=True,logs=logs))
    if world>1:dist.barrier();dist.destroy_process_group()

if __name__=='__main__':main()
