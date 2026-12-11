"""Same-pass visual-draft marginal-value gate; cancelled overlap is charged."""
import argparse,hashlib,json,mmap,os,time
from multiprocessing.connection import Connection
import joblib,numpy as np
from systems.b156_native_source_clean_policy.runtime import EarlyPair as BasePair,execute as base_execute,DIRECT
from systems.b159_native_refinement_value.collect import observable_tail

def worker(a):
    from systems.b138_state_aware_cascade.runner import Reader
    flag=mmap.mmap(a.flag_fd,1);conn=Connection(a.worker_fd)
    class Cancel:
        def is_set(self):return flag[0]!=0
    reader=Reader(a.family,a.model);conn.send(dict(ready=True,mask=os.environ['HIP_VISIBLE_DEVICES']))
    while True:
        cmd=conn.recv()
        if cmd is None:break
        try:
            if cmd.pop('cheap_text',False):
                from systems.b162_answer_boundary_pilot.run import boundary_call
                conn.send(dict(value=(boundary_call(reader,cmd['user']),None,None)))
            else:
                cancel=cmd.pop('cancellable',False);conn.send(dict(value=reader.generate(**cmd,cancel_event=Cancel() if cancel else None)))
        except Exception as error:conn.send(dict(error=repr(error)));raise

class Pair(BasePair):
    def __init__(self,family,model,gpus,headpath):
        self.family=family;self.head=json.loads(headpath.read_text());p=self.head['value_path'];assert hashlib.sha256(open(p,'rb').read()).hexdigest()==self.head['value_sha256']
        self.bundle=joblib.load(p);self.capture=False;self.observed={}
        super().__init__(family,model,gpus,worker_module=__name__)
    def send(self,actor,system,user,pages=None,cap=512,features=False,cancellable=False):
        root=bool(pages) and (self.family!='q35' or system==DIRECT)
        self.conns[actor].send(dict(system=system,user=user,pages=pages,cap=cap,features=self.capture and root,cancellable=cancellable))
    def recv(self,actor,name,trace):
        v=self.conns[actor].recv()
        if 'error' in v:raise RuntimeError(v['error'])
        value,h,u=v['value'];self.observed[actor]=(h,u);trace.append(dict(stage=name,actor=actor,**value));return value['answer'],h,u
    def send_cheap_text(self,actor,user):
        self.conns[actor].send(dict(cheap_text=True,user=user))
    def decide_root(self,actor,row,draft,root,generation):
        tick=time.perf_counter();h,u=self.observed[actor];assert u is not None
        meta=observable_tail(row,root,generation,draft,dict(logit_margin=0.,AB_mass=0.,input_tokens=0))[3:]
        parts=([h] if self.head['feature_set']=='state' else [])+[u,meta];x=np.concatenate(parts).astype(np.float64);assert np.isfinite(x).all()
        pred=self.bundle.predict(x[None])[0];score=float(np.max(pred))
        value=dict(answer='',policy_score=-score,predicted_refinement_delta=pred.tolist(),input_tokens=0,output_tokens=0,
            generation_gpu_seconds=0.,feature_gpu_seconds=0.,wall_seconds=time.perf_counter()-tick,classification_forward_only=True,
            no_additional_model_forward=True,feature_sha256=hashlib.sha256(x.tobytes()).hexdigest(),reference_used=False)
        self.pending_policy=(actor,value)

# Preserve the ordinary recv interface while evaluating the lightweight head
# directly in the scheduler; no extra worker/model call is needed.
_raw_recv=Pair.recv

def recv(self,actor,name,trace):
    if name.startswith('policy_') and hasattr(self,'pending_policy'):
        owner,v=self.pending_policy;assert owner==actor;del self.pending_policy;trace.append(dict(stage=name,actor=actor,**v));return '',None,None
    return _raw_recv(self,actor,name,trace)
Pair.recv=recv

def execute(pair,head,row,index,mode):
    pair.capture=mode=='adaptive'
    # The base DAG's metadata-only setting disables its unrelated source-NLI
    # forward. This head uses actual reader uncertainty, captured above.
    settings={**head,'feature_kind':'metadata'}
    return base_execute(pair,settings,row,index,mode)

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--worker-fd',type=int,required=True);p.add_argument('--flag-fd',type=int,required=True);worker(p.parse_args())
if __name__=='__main__':main()
