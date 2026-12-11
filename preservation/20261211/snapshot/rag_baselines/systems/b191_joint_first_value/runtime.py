"""Joint draft first; no extra model forward for the learned continuation head."""
import argparse,hashlib,json,mmap,os,time
from pathlib import Path
from multiprocessing.connection import Connection
import joblib,numpy as np
from systems.b156_native_source_clean_policy.runtime import EarlyPair
from systems.b190_budget512_confirmation.runtime import execute as full_execute
from systems.b191_joint_first_value.collect import metadata
from systems.b191_joint_first_value.train import predict
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import context

def worker(a):
    from systems.b138_state_aware_cascade.runner import Reader
    conn=Connection(a.worker_fd);reader=Reader(a.family,a.model);conn.send(dict(ready=True,mask=os.environ['HIP_VISIBLE_DEVICES']))
    while True:
        cmd=conn.recv()
        if cmd is None:break
        try:
            cmd.pop('cancellable',None);conn.send(dict(value=reader.generate(**cmd)))
        except Exception as e:conn.send(dict(error=repr(e)));raise

class Pair(EarlyPair):
    def __init__(self,family,model,gpus,config):
        self.config=config;self.family=family;p=Path(config['value_path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==config['value_sha256'];self.bundle=joblib.load(p)
        super().__init__(family,model,gpus,worker_module=__name__)
    def send(self,actor,system,user,pages=None,cap=512,features=False,cancellable=False):
        self.conns[actor].send(dict(system=system,user=user,pages=pages,cap=cap,features=features,cancellable=cancellable))

def execute(pair,row,index,mode):
    fullhead=dict(profile=pair.config['full_profile']);tick=time.perf_counter()
    if mode=='always_full':return full_execute(pair,fullhead,row,index,'always_reference')
    from systems.b156_native_source_clean_policy.native import retrieve_chunks
    global_chunks=index.retrieve(row['question']);scoped=retrieve_chunks(index,row['question'],{p['document_id'] for p in row['candidate_pages']})
    assert global_chunks==row['original_chunks'] and scoped==row['policy_chunks']
    observed=dict(row,original_chunks=global_chunks,policy_chunks=scoped)
    user='Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(scoped);trace=[]
    pair.send(0,VISUAL_PRIORITY,user,row['candidate_pages'],512,features=mode=='adaptive');joint,h,u=pair.recv(0,'joint',trace)
    value=None;digest=None;go=False;head_seconds=0.;fallback=None
    if mode=='adaptive':
        start=time.perf_counter();meta=metadata(observed,joint,trace[-1]);kind=pair.config['kind'];tail=np.concatenate([np.asarray(u,dtype=np.float32),meta[:10] if kind=='uncertainty' else meta]);x=np.concatenate([h,tail]) if kind=='state' else tail;x=x.astype(float)
        value=float(predict(pair.bundle,x[None])[0].mean());digest=hashlib.sha256(x.tobytes()).hexdigest();go=not joint.strip() or value>pair.config['threshold'];head_seconds=time.perf_counter()-start
        if go:fallback=full_execute(pair,fullhead,row,index,'always_reference');trace.extend(fallback['trace'])
    raw_full=fallback['answer'] if fallback else None
    answer=raw_full if raw_full and raw_full.strip() else joint
    if not go:answer=joint
    return dict(answer=answer.strip(),joint_answer=joint,full_answer=raw_full,continued=go,value_score=value,feature_sha256=digest,
        gpu_seconds=sum(v['generation_gpu_seconds']+v.get('feature_gpu_seconds',0.) for v in trace),response_seconds=time.perf_counter()-tick,
        trace=trace,calls_started=len(trace),classification_model_forwards=0,head_cpu_seconds=head_seconds,
        full_empty_guard=bool(go and not raw_full),online_teacher=False,true_parallel_fallback=True,two_resident_replicas_for_all_methods=True,
        live_scoped_and_global_retrieval_included=True,all_max_new_tokens_at_most512=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--worker-fd',type=int,required=True);p.add_argument('--flag-fd',type=int,required=True);worker(p.parse_args())
if __name__=='__main__':main()
