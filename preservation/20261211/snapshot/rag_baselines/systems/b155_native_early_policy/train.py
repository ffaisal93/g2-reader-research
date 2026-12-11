"""One-epoch source-supported early policy on pooled native FIT prefixes."""
import argparse,hashlib,json,os,random,time
import numpy as np
import torch
import torch.distributed as dist
from peft import LoraConfig,get_peft_model
from systems.b138_state_aware_cascade.runner import Reader,atomic
from systems.b146_cached_confidence_probe.smoke import choice_ids
from systems.b155_native_early_policy.reserve import HERE
from systems.b155_native_early_policy.policy import SYSTEM,user

def encoded(reader,row):
    messages=[{'role':'system','content':SYSTEM},{'role':'user','content':[{'type':'text','text':user(row)}]}]
    prompt=reader.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    inputs=reader.processor(text=[prompt],return_tensors='pt')
    assert inputs['input_ids'].shape[1]<=16384,('Unexpected long policy input; never silently truncate source support',row['id'],inputs['input_ids'].shape)
    return inputs

def probability(reader,inputs):
    tick=time.perf_counter();e0=torch.cuda.Event(enable_timing=True);e1=torch.cuda.Event(enable_timing=True);e0.record()
    with torch.inference_mode():
        logits=reader.model(**inputs.to('cuda'),use_cache=False,logits_to_keep=1).logits[0,-1].float();aid=choice_ids(reader.processor.tokenizer,'A');bid=choice_ids(reader.processor.tokenizer,'B');ab=torch.stack([torch.logsumexp(logits[aid],0),torch.logsumexp(logits[bid],0)]);score=float(torch.softmax(ab,0)[0]);margin=float(ab[0]-ab[1]);p=torch.softmax(logits,0);mass=float(p[aid+bid].sum())
    e1.record();torch.cuda.synchronize()
    return {'probability_A':score,'logit_margin':margin,'score_definition':'logsumexp(A-label logits) minus logsumexp(B-label logits); discriminative ranking score, not a calibrated correctness probability','AB_mass':mass,'gpu_seconds':e0.elapsed_time(e1)/1000,'wall_seconds':time.perf_counter()-tick,'input_tokens':int(inputs['input_ids'].shape[1]),'extra_vision_pass':False,'generated_answer_tokens':0,'classification_forward_only':True}

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);a=p.parse_args();rank=int(os.environ.get('SLURM_PROCID','0'));world=int(os.environ.get('SLURM_NTASKS','1'));torch.cuda.set_device(0);torch.manual_seed(155)
    if world>1:dist.init_process_group('nccl',rank=rank,world_size=world)
    path=HERE/'data/fit.jsonl';fit=list(map(json.loads,path.read_text().splitlines()));cal=list(map(json.loads,(HERE/'data'/(a.family+'_calibration.jsonl')).read_text().splitlines()));assert all(r['cascade_split']=='fit' and r['draft'].strip() for r in fit);assert all(r['cascade_split']=='calibration' for r in cal);dest=HERE/'checkpoints'/a.family/'adapter';assert not dest.exists()
    reader=Reader(a.family,a.model);core=reader.model;targets=[n for n,m in core.named_modules() if 'language_model.layers.' in n and isinstance(m,torch.nn.Linear)];assert targets
    wrapped=get_peft_model(core,LoraConfig(r=4,lora_alpha=8,lora_dropout=0.,bias='none',target_modules=targets,task_type='CAUSAL_LM'));wrapped.eval();params=[v for v in wrapped.parameters() if v.requires_grad]
    for v in params:v.data=v.data.float()
    optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.)
    counts={label:sum(r['target']==label for r in fit) for label in ['A','B']};assert all(counts.values())
    class_weights={label:len(fit)/(2*count) for label,count in counts.items()}
    cache={r['id']:encoded(reader,r) for r in fit};fit.sort(key=lambda r:(cache[r['id']]['input_ids'].shape[1],r['id']));batches=[fit[i:i+world] for i in range(0,len(fit),world)];random.Random(155).shuffle(batches);letters={k:reader.processor.tokenizer.encode(k,add_special_tokens=False) for k in ['A','B']};assert all(len(v)==1 for v in letters.values())
    with wrapped.disable_adapter():before=reader.generate('','Reply OK.',cap=4)[0]['answer']
    # A prompt-only control is essential: previous project results show that
    # fine-tuning need not outperform the untrained model on a new role.
    with wrapped.disable_adapter():
        for row in cal[rank::world]:
            value=probability(reader,encoded(reader,row)) if row['draft'].strip() else {'probability_A':0.,'AB_mass':0.,'gpu_seconds':0.,'wall_seconds':0.,'input_tokens':0,'skipped_empty_draft':True}
            atomic(HERE/'calibration_base'/a.family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json'),{'id':row['id'],'family':a.family,'target':row['target'],'eligible':bool(row['draft'].strip()),'policy':value,'weights_updated':False,'reference_or_full_answer_used_in_forward':False})
    if rank==0:atomic(HERE/'checkpoints'/a.family/'RUN.json',{'family':a.family,'fit_question_pool':512,'pooled_prefix_family_count':3,'nonempty_training_examples':len(fit),'steps':len(batches),'epoch':1,'rank':4,'alpha':8,'lr':1e-4,'class_counts':counts,'class_weights':class_weights,'weight_rule':'N_fit / (2 * class_count), computed only on nonempty FIT examples; same rule for every family','loss':'class-balanced binary CE over A/B logits, not full-vocabulary next-token CE','non_reentrant_gradient_checkpointing_during_training_only':True,'decoder_linear_targets':targets,'trainable_parameters':sum(v.numel() for v in params),'training_data_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'calibration_used_for_weight_updates':False,'full_solver_answers_or_gold_reference_in_input':False,'native_fit_only':True,'same_pooled_fit_for_every_policy_family':True,'target':'A=fully correct factual complete and exact-cited source-supported; B=continue','vision_weights_or_reading_base_weights_updated':False})
    # Raw native passages are longer than the old note-only policy inputs.
    # Non-reentrant checkpointing keeps the one-example/GPU training footprint
    # bounded without truncating source context or changing the reading base.
    core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    wrapped.train()
    start=time.perf_counter();log=[]
    for step,batch in enumerate(batches):
        row=batch[rank] if rank<len(batch) else batch[0];valid=rank<len(batch);optimizer.zero_grad(set_to_none=True);inputs=cache[row['id']].to('cuda');logits=core(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1].float();ab=torch.stack([torch.logsumexp(logits[choice_ids(reader.processor.tokenizer,'A')],0),torch.logsumexp(logits[choice_ids(reader.processor.tokenizer,'B')],0)]);loss=torch.nn.functional.cross_entropy(ab[None],torch.tensor([0 if row['target']=='A' else 1],device='cuda'))*int(valid)*class_weights[row['target']];loss.backward();total=torch.tensor([int(valid),float(loss.detach())],device='cuda')
        if world>1:dist.all_reduce(total)
        flat=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).reshape(-1) for v in params])
        if world>1:dist.all_reduce(flat)
        flat.div_(max(1.,float(total[0])));offset=0
        for v in params:v.grad=flat[offset:offset+v.numel()].view_as(v).clone();offset+=v.numel()
        assert torch.isfinite(flat).all();norm=float(torch.nn.utils.clip_grad_norm_(params,1.));optimizer.step();entry={'step':step+1,'rank':rank,'id':row['id'],'target':row['target'],'global_loss':float(total[1]/total[0].clamp_min(1)),'gradient_norm':norm,'tokens':int(inputs['input_ids'].shape[1]),'elapsed':time.perf_counter()-start};log.append(entry);print(json.dumps(entry),flush=True);del logits,loss,flat
    wrapped.eval();core.gradient_checkpointing_disable()
    with wrapped.disable_adapter():after=reader.generate('','Reply OK.',cap=4)[0]['answer']
    assert before==after,'Disabled-adapter base text output changed'
    atomic(HERE/'logs'/a.family/('rank'+str(rank)+'.json'),log)
    if rank==0:
        wrapped.save_pretrained(dest,safe_serialization=True);atomic(dest/'TRAINING_RESULT.json',{'family':a.family,'success':True,'epoch':1,'completed_steps':len(batches),'reading_base_unchanged':True,'disabled_adapter_text_parity':True,'train_wall_seconds':time.perf_counter()-start})
    if world>1:dist.barrier()
    # Evaluate the fixed one-token policy on calibration only. No answers generated.
    for row in cal[rank::world]:
        value=probability(reader,encoded(reader,row)) if row['draft'].strip() else {'probability_A':0.,'AB_mass':0.,'gpu_seconds':0.,'wall_seconds':0.,'input_tokens':0,'skipped_empty_draft':True}
        atomic(HERE/'calibration'/a.family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json'),{'id':row['id'],'family':a.family,'target':row['target'],'eligible':bool(row['draft'].strip()),'policy':value,'reference_or_full_answer_used_in_forward':False})
    if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
