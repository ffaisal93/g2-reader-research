"""One shared encoder, trained only on the identical B156 native FIT pool."""
import argparse,hashlib,json,os,random,time
import torch
import torch.distributed as dist
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b157_shared_source_encoder.model import HERE,DATA,FORMAT,Encoder,inputs

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);args=parser.parse_args()
    rank=int(os.environ.get('SLURM_PROCID','0'));world=int(os.environ.get('SLURM_NTASKS','1'));torch.cuda.set_device(0);torch.manual_seed(156)
    if world>1:dist.init_process_group('nccl',rank=rank,world_size=world)
    assert (DATA/'AUDIT.json').exists();fit_path=DATA/'fit.jsonl';fit=read(fit_path);assert all(r['cascade_split']=='fit' for r in fit)
    digest=hashlib.sha256(fit_path.read_bytes()).hexdigest();dest=HERE/'checkpoint';tokenizer=AutoTokenizer.from_pretrained(dest if dest.exists() else args.model,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(dest if dest.exists() else args.model,num_labels=2,torch_dtype=torch.float32,attn_implementation='sdpa',local_files_only=True).to('cuda')
    hyper=dict(epoch=1,seed=156,encoder_lr=2e-5,new_classifier_lr=1e-3,weight_decay=.01,input_format=FORMAT,world=world,max_tokens=int(model.config.max_position_embeddings),pooling=model.config.classifier_pooling,
        optimizer='AdamW; faster rate only for the newly initialized classifier readout',model_family_features_in_input=False)
    if not dest.exists():
        cached={r['id']:inputs(tokenizer,r)[0] for r in fit};eligible=[r for r in fit if r['draft'].strip() and cached[r['id']]['input_ids'].shape[1]<=hyper['max_tokens']]
        counts={v:sum(r['target']==v for r in eligible) for v in ['A','B']};assert all(counts.values());weights={v:len(eligible)/(2*n) for v,n in counts.items()}
        eligible.sort(key=lambda r:(cached[r['id']]['input_ids'].shape[1],r['id']));batches=[eligible[i:i+world] for i in range(0,len(eligible),world)];random.Random(156).shuffle(batches)
        encoder=[p for n,p in model.named_parameters() if not n.startswith('classifier.')];readout=[p for n,p in model.named_parameters() if n.startswith('classifier.')];assert readout
        optimizer=torch.optim.AdamW([dict(params=encoder,lr=hyper['encoder_lr']),dict(params=readout,lr=hyper['new_classifier_lr'])],weight_decay=hyper['weight_decay'])
        params=list(model.parameters());checkpoint=HERE/'progress.pt';completed=0;log=[]
        if checkpoint.exists():
            state=torch.load(checkpoint,map_location='cpu',weights_only=False);assert state['fit_sha256']==digest and state['hyper']==hyper
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);completed=state['step'];log=state['log'];rng=state['rng'][rank];torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state(rng['gpu']);del state
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.train();tick=time.perf_counter()
        for step,batch in enumerate(batches):
            if step<completed:continue
            r=batch[rank] if rank<len(batch) else batch[0];valid=rank<len(batch);optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(**cached[r['id']].to('cuda')).logits.float()
            loss=torch.nn.functional.cross_entropy(logits,torch.tensor([int(r['target']=='A')],device='cuda'))*weights[r['target']]*int(valid);loss.backward()
            totals=torch.tensor([int(valid),float(loss.detach())],device='cuda')
            if world>1:dist.all_reduce(totals)
            flat=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
            if world>1:dist.all_reduce(flat)
            flat.div_(max(1.,float(totals[0])));offset=0
            for p in params:p.grad=flat[offset:offset+p.numel()].view_as(p).clone();offset+=p.numel()
            assert torch.isfinite(flat).all();norm=float(torch.nn.utils.clip_grad_norm_(params,1.));optimizer.step();del flat,logits,loss
            entry=dict(step=step+1,loss=float(totals[1]/totals[0].clamp_min(1)),gradient_norm=norm,elapsed=time.perf_counter()-tick);log.append(entry)
            if rank==0:print(json.dumps(entry),flush=True)
            if (step+1)%32==0 or step+1==len(batches):
                rng=dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state());states=[None]*world
                if world>1:dist.all_gather_object(states,rng)
                else:states=[rng]
                if rank==0:
                    temp=checkpoint.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step+1,fit_sha256=digest,hyper=hyper,rng=states,log=log),temp);os.replace(temp,checkpoint)
                if world>1:dist.barrier()
        model.eval();model.gradient_checkpointing_disable();optimizer.zero_grad(set_to_none=True);del optimizer
        if rank==0:
            staging=HERE/'checkpoint.incomplete';model.config.id2label={0:'CONTINUE',1:'RETURN'};model.config.label2id={'CONTINUE':0,'RETURN':1};model.save_pretrained(staging,safe_serialization=True);tokenizer.save_pretrained(staging)
            atomic(staging/'TRAINING_RESULT.json',dict(success=True,prototype_only=True,hyper=hyper,fit_sha256=digest,fit_examples=len(fit),eligible_fit_examples=len(eligible),skipped_unsupported_contexts=len(fit)-len(eligible),class_counts=counts,class_weights=weights,reader_model_weights_updated=False,shared_weights_for_all_three_reader_models=True,fresh_test_used=False,steps=len(batches),log=log));os.replace(staging,dest)
        if world>1:dist.barrier()
    model.eval();probe=Encoder(dest,model=model,tokenizer=tokenizer)
    for family in ['q3','q35','gemma4_e4b']:
        rows=read(DATA/(family+'_calibration.jsonl'))
        for row in rows[rank::world]:
            path=HERE/'calibration'/family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')
            if path.exists():continue
            score=probe.score(row);atomic(path,dict(id=row['id'],family=family,target=row['target'],policy=score,eligible=score['eligible'],same_shared_encoder=True,reference_or_future_full_answer_in_forward=False))
    if world>1:dist.barrier();dist.destroy_process_group()

if __name__=='__main__':main()
