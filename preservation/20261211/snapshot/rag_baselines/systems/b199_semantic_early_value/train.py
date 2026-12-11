"""One shared small encoder predicts future refinement value from current observations.

Future answers, references and paper IDs never enter the model. Signed targets
are the frozen teacher's actual three-metric full-minus-current quality deltas.
This is a development screen, not a confirmation result.
"""
import argparse,hashlib,json,os,random,time
from pathlib import Path
import torch
import torch.distributed as dist
import numpy as np
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from systems.b191_joint_first_value.collect import ROOT,SOURCE,HERE as BANK
from systems.b156_native_source_clean_policy.native import read,atomic

HERE=ROOT/'experiments/b199_semantic_early_value';KEYS=['correct','factually_correct','complete']
FORMAT='Reader family: {family}\nQuestion: {q}\n\nCurrent answer draft:\n{a}\n\nRetrieved supporting passages:\n{context}'

def data(split):
    mapping=json.loads((BANK/'teacher/MAP.json').read_text());source={r['id']:r for r in read(SOURCE/'splits'/split/'generation.jsonl')};out=[]
    for family in ['q3','q35']:
        for p in sorted((BANK/'states'/split/family).glob('*.json')):
            r=json.loads(p.read_text());row=source[r['id']];a=r['joint_answer'];b=r['reference_answer'];g=[]
            for arm in ['joint','full']:
                uid=mapping[split+'::'+family+'::'+arm+'::'+r['id']]
                grade=json.loads((BANK/'teacher/primary'/(uid+'.json')).read_text())['judge'];g.append([int(grade[k]) for k in KEYS])
            if not b.strip():g[1]=g[0]
            chunks=[];seen=set()
            for c in row['policy_chunks']+row['original_chunks']:
                if c['chunk_id'] not in seen:chunks.append(c['text']);seen.add(c['chunk_id'])
            # The future candidate is used only to construct offline labels.
            # Online inputs contain the current draft and observed passages.
            common=dict(q=row['question'][:2000],context='\n\n'.join(s[:700] for s in chunks[:10]))
            ab=FORMAT.format(**common,family=family,a=a[:4000]);ba=ab
            out.append(dict(id=r['id'],family=family,ab=ab,ba=ba,grades=g,target=(np.asarray(g[1])-np.asarray(g[0])).tolist()))
    return out

def tokenize(tokenizer,text):return tokenizer(text,return_tensors='pt',truncation=True,max_length=4096)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);a=p.parse_args()
    rank=int(os.environ.get('SLURM_PROCID','0'));world=int(os.environ.get('SLURM_NTASKS','1'));torch.cuda.set_device(0);torch.manual_seed(198)
    if world>1:dist.init_process_group('nccl',rank=rank,world_size=world)
    fit=data('fit');assert len(fit)==1024
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True);dest=HERE/'checkpoint'
    model=AutoModelForSequenceClassification.from_pretrained(dest if dest.exists() else a.model,num_labels=3,
        torch_dtype=torch.float32,attn_implementation='sdpa',local_files_only=True).to('cuda')
    hyper=dict(epoch=1,seed=198,encoder_lr=2e-5,new_classifier_lr=1e-3,weight_decay=.01,max_tokens=4096,
        shared_reader_family_weights=True,train_both_answer_orders=False,online_score='signed predicted future quality gain given only question/current draft/retrieved text',loss='signed three-metric MSE',world=world)
    if not dest.exists():
        examples=[(r,order) for r in fit for order in ['ab']];random.Random(198).shuffle(examples)
        batches=[examples[i:i+world] for i in range(0,len(examples),world)]
        encoder=[v for n,v in model.named_parameters() if not n.startswith('classifier.')];head=[v for n,v in model.named_parameters() if n.startswith('classifier.')];assert head
        opt=torch.optim.AdamW([dict(params=encoder,lr=hyper['encoder_lr']),dict(params=head,lr=hyper['new_classifier_lr'])],weight_decay=.01)
        params=list(model.parameters());progress=HERE/'progress.pt';start_step=0;log=[]
        if progress.exists():
            s=torch.load(progress,map_location='cpu',weights_only=False);assert s['hyper']==hyper;model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);start_step=s['step'];log=s['log'];torch.set_rng_state(s['rng'][rank]['cpu']);torch.cuda.set_rng_state(s['rng'][rank]['gpu']);del s
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.train();tick=time.perf_counter()
        for step,batch in enumerate(batches):
            if step<start_step:continue
            r,order=batch[rank] if rank<len(batch) else batch[0];valid=rank<len(batch);x=tokenize(tokenizer,r[order]).to('cuda');target=torch.tensor([r['target']],dtype=torch.float32,device='cuda')*(1 if order=='ab' else -1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(**x).logits.float();loss=torch.nn.functional.mse_loss(prediction,target)*int(valid)
            loss.backward();totals=torch.tensor([int(valid),float(loss.detach())],device='cuda')
            if world>1:dist.all_reduce(totals)
            flat=torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).reshape(-1) for v in params])
            if world>1:dist.all_reduce(flat)
            flat.div_(max(1.,float(totals[0])));offset=0
            for v in params:v.grad=flat[offset:offset+v.numel()].view_as(v).clone();offset+=v.numel()
            assert torch.isfinite(flat).all();norm=float(torch.nn.utils.clip_grad_norm_(params,1.));opt.step();del flat,x,prediction,loss
            log.append(dict(step=step+1,loss=float(totals[1]/totals[0].clamp_min(1)),gradient_norm=norm,elapsed=time.perf_counter()-tick))
            if rank==0:print(json.dumps(log[-1]),flush=True)
            if (step+1)%32==0 or step+1==len(batches):
                rng=dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state());states=[None]*world
                if world>1:dist.all_gather_object(states,rng)
                else:states=[rng]
                if rank==0:
                    tmp=progress.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step+1,hyper=hyper,rng=states,log=log),tmp);os.replace(tmp,progress)
                if world>1:dist.barrier()
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-150:
                # Resume only from a synchronized checkpoint, never incomplete
                # optimizer state. Up to31 uncommitted steps may be replayed.
                if world>1:dist.barrier();dist.destroy_process_group()
                return
        model.eval();model.gradient_checkpointing_disable();opt.zero_grad(set_to_none=True);del opt
        if rank==0:
            staging=HERE/'checkpoint.incomplete';model.save_pretrained(staging,safe_serialization=True);tokenizer.save_pretrained(staging)
            atomic(staging/'TRAINING_RESULT.json',dict(hyper=hyper,fit_questions_per_family=512,question_source_papers_shared_between_families=True,
                total_order_augmented_examples=1024,confirmation_loaded=False,log=log));os.replace(staging,dest)
        if world>1:dist.barrier()
    model.eval();cal=data('calibration')
    for r in cal[rank::world]:
        path=HERE/'calibration'/r['family']/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
        if path.exists():continue
        outputs=[];gpu=0.;wall=0.
        with torch.inference_mode():
            for order in ['ab']:
                x=tokenize(tokenizer,r[order]).to('cuda');start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);torch.cuda.synchronize();tick=time.perf_counter();start.record()
                with torch.autocast('cuda',dtype=torch.bfloat16):v=model(**x).logits.float()
                end.record();torch.cuda.synchronize();wall+=time.perf_counter()-tick;gpu+=start.elapsed_time(end)/1000;outputs.append(v[0].cpu().numpy())
        pred=outputs[0];use=bool(pred.mean()>0);g=np.asarray(r['grades'])
        atomic(path,dict(id=r['id'],family=r['family'],prediction=pred.tolist(),use_full=use,grades=r['grades'],chosen_grade=g[int(use)].tolist(),
            encoder_gpu_seconds=gpu,encoder_response_seconds=wall,cold_collection_timing_not_cost_proof=True,confirmation_used=False))
    if world>1:dist.barrier();dist.destroy_process_group()

if __name__=='__main__':main()
