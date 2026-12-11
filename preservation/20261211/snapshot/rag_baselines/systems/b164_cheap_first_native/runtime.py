"""Cheap text first, CPU value decision, otherwise the unchanged full program."""
import argparse,hashlib,mmap,time
from multiprocessing.connection import Connection
from pathlib import Path
import joblib,numpy as np
from systems.b156_native_source_clean_policy.runtime import EarlyPair as BasePair,execute as full_execute
from systems.b164_cheap_first_native.collect import candidate

def features(kind,hidden,uncertainty,metadata):
    parts=[np.asarray(metadata)] if kind=='metadata' else [np.asarray(uncertainty),np.asarray(metadata)]
    if kind=='state':parts.insert(0,np.asarray(hidden))
    x=np.concatenate(parts).astype(np.float64)
    assert np.isfinite(x).all()
    return x

def worker(a):
    import torch
    from systems.b138_state_aware_cascade.runner import Reader
    flag=mmap.mmap(a.flag_fd,1);conn=Connection(a.worker_fd)
    class Cancel:
        def is_set(self):return flag[0]!=0
    assert torch.cuda.device_count()==1
    reader=Reader(a.family,a.model)
    conn.send(dict(ready=True,mask=__import__('os').environ['HIP_VISIBLE_DEVICES']))
    while True:
        cmd=conn.recv()
        if cmd is None:break
        try:
            if cmd.pop('cheap',False):
                value,h,u,metadata=candidate(reader,cmd['row'],capture=cmd['capture'])
                conn.send(dict(cheap=value,hidden=h,uncertainty=u,metadata=metadata))
            else:
                cancel=cmd.pop('cancellable',False)
                conn.send(dict(value=reader.generate(**cmd,cancel_event=Cancel() if cancel else None)))
        except Exception as e:
            conn.send(dict(error=repr(e)));raise

class Pair(BasePair):
    def __init__(self,family,model,gpus,head):
        path=Path(head['value_path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==head['value_sha256']
        self.bundle=joblib.load(path);self.head=head
        super().__init__(family,model,gpus,worker_module=__name__)
    def cheap(self,row,capture=None):
        # The unused replica stays idle: no image prefill, search, or full
        # continuation can begin before this decision.
        observed={k:row[k] for k in ['question','original_chunks','candidate_pages']}
        self.conns[0].send(dict(cheap=True,row=observed,capture=self.head['capture_same_pass_features'] if capture is None else capture))
        reply=self.conns[0].recv()
        if 'error' in reply:raise RuntimeError(reply['error'])
        return reply

def execute(pair,head,row,index,mode='adaptive'):
    if mode=='always_reference':return full_execute(pair,dict(profile=head['profile']),row,index,'always_reference')
    assert mode in ['adaptive','cheap_only']
    tick=time.perf_counter();pair.flag[0]=0
    chunks=index.retrieve(row['question'])
    assert chunks==row['original_chunks'],'Changed original-query textual retrieval'
    class SharedRetrieval:
        def retrieve(self,query):
            return chunks if query==row['question'] else index.retrieve(query)
    reply=pair.cheap(row,capture=False if mode=='cheap_only' else None)
    v=reply['cheap'];gen=v['generation'];score=None;gate_seconds=0.
    if mode=='adaptive' and v['eligible']:
        gate_start=time.perf_counter()
        from systems.b164_cheap_first_native.train import predict
        x=features(head['feature_set'],reply['hidden'],reply['uncertainty'],reply['metadata'])
        score=-float(predict(pair.bundle,x[None])[0]);gate_seconds=time.perf_counter()-gate_start
    accept=mode=='cheap_only' or (score is not None and score>=head['margin'])
    prefix_elapsed=time.perf_counter()-tick
    trace=[dict(stage='cheap_text',actor=0,**gen)]
    cost=gen['generation_gpu_seconds']+gen.get('feature_gpu_seconds',0.)
    if accept:
        result=dict(answer=v['answer'].strip(),profile=head['profile'],exit_stage='cheap_text',
            response_seconds=prefix_elapsed,service_seconds=prefix_elapsed,answer_ready_seconds=prefix_elapsed,
            gpu_seconds=cost,calls_started=1,policy_forwards=0,trace=trace,
            visual_reader_started=False,fallback_program_unchanged=True)
    else:
        # The cheap draft is deliberately absent from all fallback prompts.
        result=full_execute(pair,dict(profile=head['profile']),row,SharedRetrieval(),'always_reference')
        result=dict(result,exit_stage='full_after_cheap',gpu_seconds=result['gpu_seconds']+cost,
            calls_started=result['calls_started']+1,trace=trace+result['trace'],
            response_seconds=time.perf_counter()-tick,service_seconds=time.perf_counter()-tick,
            answer_ready_seconds=result['answer_ready_seconds']+prefix_elapsed,
            visual_reader_started=True,fallback_program_unchanged=True)
    result.update(cheap_answer=v['answer'],cheap_input_sha256=v['input_sha256'],policy_score=score,
        gate_seconds=gate_seconds,metadata=reply['metadata'].tolist(),
        sequential_cheap_before_any_visual_work=True,cheap_generation_features_charged=True,
        feature_set=head['feature_set'],two_gpu_replicas_available=True,
        cost_scope='Active generation/features GPU intervals, including rejected cheap work; original textual retrieval, CPU gate and worker IPC included in response latency. The original retrieval is shared with a rejected fallback, not run twice. Not allocated billing.')
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True)
    p.add_argument('--worker-fd',type=int,required=True);p.add_argument('--flag-fd',type=int,required=True)
    worker(p.parse_args())

if __name__=='__main__':main()
