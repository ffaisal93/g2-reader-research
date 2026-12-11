"""One solver-prefill token, no images or full answer regeneration."""
import argparse,hashlib,json,os,time
import numpy as np
from systems.b178_solver_prefill_value.data import HERE,SOURCE,inputs
from systems.b156_native_source_clean_policy.native import read,atomic


def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args()
    reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
    for split in ['fit','calibration']:
        rows=read(SOURCE/'splits'/split/'generation.jsonl')[a.shard_index::8]
        for row in rows:
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-45:return
            stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'states'/split/a.family/(stem+'.json')
            if dest.exists():continue
            system,user,prefix,stages,metadata=inputs(a.family,row,split)
            pooled=[]
            def norm_pool(module,args,output):
                import torch
                v=(output[0] if isinstance(output,tuple) else output).detach().float()
                pooled.append(torch.cat([v[:,-1,:],v.mean(1),v[:,-min(256,v.shape[1]):,:].mean(1)],dim=-1).squeeze(0))
            hook=reader.norm.register_forward_hook(norm_pool)
            try:generation,h,u=reader.generate(system,user,cap=1,features=True)
            finally:hook.remove()
            assert generation['input_tokens']==stages['solve']['input_tokens'],('Reconstructed solver input mismatch',a.family,row['id'])
            assert len(h)%3==0
            # Exactly the last prompt-token norm state, not answer-decoder
            # states or a separate source-entailment prompt.
            assert len(pooled)==1,'Exactly one normal solver prefill, no answer decoder forward'
            hidden=pooled[0].cpu().numpy();entropy=np.asarray([u[11]],dtype=np.float32)
            meta=np.concatenate([metadata,[generation['input_tokens']]]).astype(np.float32)
            assert np.isfinite(hidden).all() and np.isfinite(entropy).all() and np.isfinite(meta).all()
            dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix('.npz.tmp')
            with temp.open('wb') as stream:np.savez_compressed(stream,hidden=hidden,uncertainty=entropy,metadata=meta)
            os.replace(temp,dest.with_suffix('.npz'))
            atomic(dest,dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],split=split,
                root_draft=prefix['draft'],eligible=bool(prefix['draft'].strip()),generation=generation,
                original_solver_tokens=stages['solve']['input_tokens'],hidden_dimensions=len(hidden),
                state_pooling='last_prompt_token + mean_prompt + mean_last256_prompt_tokens',
                input_sha256=hashlib.sha256(json.dumps([system,user],ensure_ascii=False).encode()).hexdigest(),
                final_answer_or_reference_used_by_features=False,visual_encoding_calls=0,
                features_from_actual_solver_prefill=True,confirmation_used=False))
        print(json.dumps(dict(family=a.family,split=split,shard=a.shard_index,complete=True)),flush=True)


if __name__=='__main__':main()
