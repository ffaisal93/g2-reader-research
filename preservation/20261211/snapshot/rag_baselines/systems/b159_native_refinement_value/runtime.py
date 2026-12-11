"""Frozen-reader value probe; no answer generation or teacher in the check."""
import argparse,mmap,time
from multiprocessing.connection import Connection
import numpy as np
from systems.b156_native_source_clean_policy.runtime import EarlyPair as BasePair
from systems.b159_native_refinement_value.collect import vector_forward,observable_tail

def risk_score(vector,weights):
    x=np.asarray(vector,dtype=np.float64)
    assert x.shape==weights['mean'].shape==weights['scale'].shape==weights['coef'].shape
    z=float(np.dot((x-weights['mean'])/weights['scale'],weights['coef'])+weights['intercept'])
    # Stable negative P(continuing improves at least one primary metric).
    return -float(1/(1+np.exp(-z))) if z>=0 else -float(np.exp(z)/(1+np.exp(z)))

def worker(a):
    import torch
    from systems.b138_state_aware_cascade.runner import Reader
    flag=mmap.mmap(a.flag_fd,1);conn=Connection(a.worker_fd)
    class Cancel:
        def is_set(self):return flag[0]!=0
    assert torch.cuda.device_count()==1
    reader=Reader(a.family,a.model);weights=dict(np.load(a.value_path))
    conn.send(dict(ready=True,mask=__import__('os').environ['HIP_VISIBLE_DEVICES']))
    while True:
        cmd=conn.recv()
        if cmd is None:break
        try:
            if cmd.pop('policy',False):
                tick=time.perf_counter()
                if a.feature_kind=='metadata':
                    dummy=dict(logit_margin=0.,AB_mass=0.,input_tokens=0)
                    vector=observable_tail(cmd['row'],cmd['root'],cmd['generation'],cmd['draft'],dummy)[3:]
                    probe=dict(input_tokens=0,gpu_seconds=0.);digest=None
                else:vector,probe,digest=vector_forward(reader,cmd['row'],cmd['root'],cmd['generation'],cmd['draft'])
                score=risk_score(vector,weights)
                value=dict(answer='A' if score>=-.5 else 'B',policy_score=score,
                    input_tokens=probe['input_tokens'],output_tokens=0,generation_gpu_seconds=probe['gpu_seconds'],
                    feature_gpu_seconds=0.,wall_seconds=time.perf_counter()-tick,classification_forward_only=True,
                    reading_base_modules_restored=True,score_definition='Negative predicted probability that continuing improves any primary metric; threshold calibrated on development only.',
                    policy_input_sha256=digest,feature_dimension=len(vector),feature_kind=a.feature_kind,
                    no_additional_model_forward=a.feature_kind=='metadata')
                result=(value,None,None)
            else:
                cancel=cmd.pop('cancellable',False)
                result=reader.generate(**cmd,cancel_event=Cancel() if cancel else None)
            conn.send(dict(value=result))
        except Exception as e:
            conn.send(dict(error=repr(e)));raise

class EarlyPair(BasePair):
    def __init__(self,family,model,gpus,value_path,feature_kind='full'):
        super().__init__(family,model,gpus,worker_module=__name__,extra_worker_args=['--value-path',str(value_path),'--feature-kind',feature_kind])
    def decide_root(self,actor,row,draft,root,generation):
        # Explicit whitelist: neither gold document ID nor later stages cross
        # the worker boundary. Text-root context remains what that root read.
        observed={k:row[k] for k in ['id','question','candidate_pages','original_chunks','policy_chunks']}
        gen={k:generation[k] for k in ['input_tokens','output_tokens','max_tokens']}
        self.conns[actor].send(dict(policy=True,row=observed,draft=draft,root=root,generation=gen))

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True)
    p.add_argument('--value-path',required=True);p.add_argument('--worker-fd',type=int,required=True);p.add_argument('--flag-fd',type=int,required=True)
    p.add_argument('--feature-kind',choices=['full','metadata'],default='full')
    worker(p.parse_args())

if __name__=='__main__':main()
