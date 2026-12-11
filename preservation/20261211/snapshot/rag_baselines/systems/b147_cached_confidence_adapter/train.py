"""Confidence-only LoRA: frozen answer prefix, train only the cached check suffix.

One epoch on the existing source-disjoint FIT partition. No confirmation data.
Replicated workers explicitly average gradients once per global batch.
"""
import argparse, hashlib, json, math, os, random, time
from pathlib import Path
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from systems.b138_state_aware_cascade.runner import Reader, ROOT, atomic
from systems.b138_state_aware_cascade.canonical import key
from systems.b139_shared_prefix_controller.run import EXP, bm, context, DIRECT, reader_prompt, GENERIC_QA_PROMPT
from systems.b136_text_only_rag.run import SYSTEM as TEXT
from systems.b104_visdom_reader.run_visdom import extract_sections
from systems.b146_cached_confidence_probe.reader import CHECK
from systems.b146_cached_confidence_probe.gradient_smoke import regular_cache
from systems.b146_cached_confidence_probe.cache_grad import functional_recurrent_cache
from systems.b146_cached_confidence_probe import smoke as helper

HERE=ROOT/'experiments/b147_cached_confidence_adapter'
OLD=ROOT/'experiments/b146_cached_confidence_probe'
SOURCE=ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl'
MODES=['direct','text','reference_prefix']
def assigned_mode(qid):
    return MODES[int(hashlib.sha256(('b147-fixed-prefix-v1'+qid).encode()).hexdigest(),16)%3]

def prompt(row, mode, reference, index):
    if mode=='text':return TEXT,'Question: '+row['question']+'\n\nRetrieved text chunks:\n'+context(index.retrieve(row['question'])),None,512,'plain'
    if mode=='reference_prefix' and reference['prefix']=='visual':return '',reader_prompt(row['question'],GENERIC_QA_PROMPT,'visual'),row['candidate_pages'],512,'sections'
    return DIRECT,'Question: '+row['question'],row['candidate_pages'],256 if mode=='reference_prefix' else 512,'plain'

def cached_training_inputs(reader, output, old, answer):
    helper.CHECK=CHECK.format(candidate=answer)
    tail,_=helper.suffix(reader,output)
    full=torch.cat([output.sequences,tail],1).clone()
    mask=torch.cat([old['attention_mask'],torch.ones((1,full.shape[1]-old['attention_mask'].shape[1]),device='cuda',dtype=old['attention_mask'].dtype)],1)
    cache=regular_cache(output.past_key_values)
    patched=functional_recurrent_cache(cache)
    length=int(cache.get_seq_length());next_length=int(full.shape[1]-length)
    kwargs={'attention_mask':mask,'past_key_values':cache,'use_cache':True,'logits_to_keep':1}
    for name in ['token_type_ids','mm_token_type_ids']:
        if name in old:
            value=old[name];kwargs[name]=torch.cat([value,torch.zeros((1,full.shape[1]-value.shape[1]),dtype=value.dtype,device=value.device)],1)
    core=reader.model
    kwargs['position_ids']=core._prepare_position_ids_for_generation(full,kwargs)
    prepared=core.prepare_inputs_for_generation(full,next_sequence_length=next_length,is_first_iteration=False,**kwargs)
    assert prepared['input_ids'].shape[1]==next_length
    return prepared,patched,next_length

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--max-steps',type=int,default=0);p.add_argument('--output-tag',default='adapter');a=p.parse_args()
    rank=int(os.environ.get('SLURM_PROCID','0'));world=int(os.environ.get('SLURM_NTASKS','1'))
    torch.cuda.set_device(0);torch.manual_seed(147);random.seed(147)
    if world>1:dist.init_process_group('nccl',rank=rank,world_size=world)
    dest=HERE/'checkpoints'/a.family/a.output_tag
    if dest.exists():raise RuntimeError('Refusing to overwrite existing adapter '+str(dest))
    rows=[r for r in map(json.loads,SOURCE.read_text().splitlines()) if r['cascade_split']=='fit'];assert len(rows)==384
    records={};examples=[]
    for row in rows:
        mode=assigned_mode(row['id']);stem=hashlib.sha256(row['id'].encode()).hexdigest();v=json.loads((OLD/'development'/a.family/mode/(stem+'.json')).read_text())
        if v['answer'].strip():examples.append((row,mode));records[row['id']]=v
    # Match long drafts within a global batch, then shuffle batch order.
    examples.sort(key=lambda x:(records[x[0]['id']]['generation']['generation_gpu_seconds'],x[0]['id']))
    batches=[examples[i:i+world] for i in range(0,len(examples),world)];random.Random(147).shuffle(batches)
    if a.max_steps:batches=batches[:a.max_steps]
    reference=json.loads((EXP/'frozen/READY.json').read_text())['models'][a.family]['selected']
    bm.CHUNKS=EXP/'natural_transfer/corpus';index=bm.BM25('all')
    reader=Reader(a.family,a.model);core=reader.model
    targets=[name for name,module in core.named_modules() if 'language_model.layers.' in name and isinstance(module,torch.nn.Linear)];assert targets
    wrapped=get_peft_model(core,LoraConfig(r=4,lora_alpha=8,lora_dropout=0.,bias='none',target_modules=targets,task_type='CAUSAL_LM'));wrapped.eval()
    params=[v for v in wrapped.parameters() if v.requires_grad]
    for v in params:v.data=v.data.float()
    optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.)
    canonical={letter:reader.processor.tokenizer.encode(letter,add_special_tokens=False) for letter in ['A','B']}
    assert all(len(v)==1 for v in canonical.values())
    parity_row=rows[0]
    with wrapped.disable_adapter():parity_before=reader.generate(DIRECT,'Question: '+parity_row['question'],parity_row['candidate_pages'],64)[0]['answer']
    if rank==0:
        atomic(HERE/'checkpoints'/a.family/(a.output_tag+'_RUN.json'),{'family':a.family,'fit_questions':384,'nonempty_assigned_examples':len(examples),'global_batch':world,'planned_steps':len(batches),'epoch':1,'learning_rate':1e-4,'rank':4,'alpha':8,'target_names':targets,'trainable_parameters':sum(v.numel() for v in params),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'fit_ids':[x[0]['id'] for batch in batches for x in batch],'mode_assignment':'sha256(b147-fixed-prefix-v1 + id) modulo 3, identical across families','target':'A iff exact candidate is correct AND factual AND complete; otherwise B','base_generation_adapter_disabled':True,'only_cached_suffix_has_gradient':True,'evaluation_records_used':False})
    start=time.perf_counter();log=[]
    for step,batch in enumerate(batches):
        row,mode=batch[rank] if rank<len(batch) else batch[0];padding=rank>=len(batch)
        system,user,pages,cap,fmt=prompt(row,mode,reference,index);captured={};original=core.generate
        def capture(*args,**kwargs):
            output=original(*args,**kwargs);captured.update(output=output,kwargs=kwargs);return output
        core.generate=capture
        try:
            with wrapped.disable_adapter():value=reader.generate(system,user,pages,cap)[0]
        finally:core.generate=original
        answer=extract_sections(value['answer'])['Answer'].strip() if fmt=='sections' else value['answer'].strip()
        uid=key(row['id'],answer);gradepath=OLD/'primary/judgments'/('anonymous__'+uid+'.json')
        valid=not padding and bool(answer) and gradepath.exists()
        target=None
        if valid:
            grade=json.loads(gradepath.read_text())['judge'];target='A' if all(grade[k] for k in ['correct','factually_correct','complete']) else 'B'
        prepared,patched,suffix_length=cached_training_inputs(reader,captured['output'],captured['kwargs'],answer)
        optimizer.zero_grad(set_to_none=True)
        logits=core(**prepared).logits[0,-1].float()
        loss=torch.nn.functional.cross_entropy(logits[None],torch.tensor([canonical[target or 'B'][0]],device='cuda'))*float(valid)
        loss.backward()
        total=torch.tensor([float(valid),float(loss.detach())],device='cuda')
        if world>1:dist.all_reduce(total)
        flat=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).reshape(-1) for v in params])
        if world>1:dist.all_reduce(flat)
        flat.div_(max(1.,float(total[0])))
        offset=0
        for v in params:
            v.grad=flat[offset:offset+v.numel()].view_as(v).clone();offset+=v.numel()
        assert torch.isfinite(flat).all(),'Nonfinite gradients'
        norm=float(torch.nn.utils.clip_grad_norm_(params,1.))
        if total[0]>0:optimizer.step()
        info={'step':step+1,'rank':rank,'id':row['id'],'mode':mode,'valid':valid,'padding':padding,'exact_uid':uid,'target':target,'base_candidate_matches_stored':answer==records[row['id']]['answer'].strip(),'global_valid':int(total[0]),'global_loss':float(total[1]/total[0].clamp_min(1)),'gradient_norm':norm,'functional_recurrent_layers':patched,'suffix_tokens':suffix_length,'wall_seconds':time.perf_counter()-start}
        log.append(info);print(json.dumps(info),flush=True)
        del prepared,logits,loss,flat,captured
    with wrapped.disable_adapter():parity_after=reader.generate(DIRECT,'Question: '+parity_row['question'],parity_row['candidate_pages'],64)[0]['answer']
    assert parity_after==parity_before,'Disabled-adapter base answer changed'
    atomic(HERE/'training_logs'/a.family/(a.output_tag+'_rank'+str(rank)+'.json'),log)
    if world>1:dist.barrier()
    if rank==0:
        wrapped.save_pretrained(dest,safe_serialization=True)
        atomic(dest/'TRAINING_RESULT.json',{'family':a.family,'completed_steps':len(batches),'epoch':1,'disabled_adapter_base_answer_unchanged':True,'training_wall_seconds':time.perf_counter()-start,'rank_logs':world,'success':True,'training_scope':'confidence-only suffix; answer-generating base unchanged'})
    if world>1:dist.destroy_process_group()
if __name__=='__main__':main()
