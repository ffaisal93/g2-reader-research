"""Matched native serving: cached confidence gate or a separately charged cheap prefix."""
import argparse,hashlib,json,mmap,os,subprocess,sys,time
from pathlib import Path
from multiprocessing.connection import Connection

def worker(a):
    from systems.b146_cached_confidence_probe.reader import ProbeReader
    import torch
    flag=mmap.mmap(a.flag_fd,1);conn=Connection(a.worker_fd)
    class Cancel:
        def is_set(self):return flag[0]!=0
    assert torch.cuda.device_count()==1
    if a.policy_adapter:
        from systems.b147_cached_confidence_adapter.reader import AdapterProbeReader
        reader=AdapterProbeReader(a.family,a.model,a.policy_adapter)
    else:reader=ProbeReader(a.family,a.model)
    conn.send({'ready':True,'mask':os.environ['HIP_VISIBLE_DEVICES']})
    while True:
        cmd=conn.recv()
        if cmd is None:break
        probe=cmd.pop('probe',False);cancel=cmd.pop('cancellable',False)
        try:
            if probe:
                cmd.pop('features',None);value,h,f=reader.candidate(**cmd)
                value['feature_gpu_seconds']=value.get('feature_gpu_seconds',0.)+value['probe_gpu_seconds'];value['feature_seconds']=value.get('feature_seconds',0.)+value['probe_wall_seconds'];value['probe_charged_in_feature_gpu_seconds']=True
                result=(value,h,f)
            else:result=reader.generate(**cmd,cancel_event=Cancel() if cancel else None)
            conn.send({'value':result})
        except Exception as e:conn.send({'error':repr(e)});raise

class ProbePair:
    def __init__(self,family,model,gpus,reference_prefix,adapter_path=None):
        import socket
        self.reference_prefix=reference_prefix;self.flag_fd=os.memfd_create('b146_cancel');os.ftruncate(self.flag_fd,1);self.flag=mmap.mmap(self.flag_fd,1);self.conns=[];self.procs=[];self.masks=[]
        for gpu in gpus:
            p,c=socket.socketpair();fd=c.fileno();env={**os.environ,'HIP_VISIBLE_DEVICES':str(gpu)};env.pop('ROCR_VISIBLE_DEVICES',None)
            for key in ['MIOPEN_USER_DB_PATH','MIOPEN_CUSTOM_CACHE_DIR','TRITON_CACHE_DIR']:
                env[key]=env.get(key,os.environ.get('TMPDIR','/tmp'))+'/actor_'+str(gpu);os.makedirs(env[key],exist_ok=True)
            args=[sys.executable,'-m','systems.b146_cached_confidence_probe.runtime','--family',family,'--worker-fd',str(fd),'--flag-fd',str(self.flag_fd)]
            if model:args+=['--model',model]
            if adapter_path:args+=['--policy-adapter',str(adapter_path)]
            proc=subprocess.Popen(args,env=env,pass_fds=(fd,self.flag_fd));c.close();self.procs.append(proc);self.conns.append(Connection(p.detach()))
        for c in self.conns:
            message=c.recv();assert message.get('ready'),message;self.masks.append(message['mask'])
        assert len(set(self.masks))==2
    def send(self,actor,system,user,pages=None,cap=512,features=False,cancellable=False):
        value=dict(system=system,user=user,pages=pages,cap=cap,features=False,cancellable=cancellable)
        if features:value.update(probe=True,candidate_format='sections' if self.reference_prefix=='visual' else 'plain')
        self.conns[actor].send(value)
    def send_probe(self,system,user,pages=None,cap=512,reject_at_cap=False,abstention_marker=None):self.conns[0].send(dict(system=system,user=user,pages=pages,cap=cap,probe=True,candidate_format='plain',reject_at_cap=reject_at_cap,abstention_marker=abstention_marker))
    def recv(self,actor,name,trace):
        v=self.conns[actor].recv()
        if 'error' in v:raise RuntimeError(v['error'])
        value,h,f=v['value'];trace.append({'stage':name,**value});return value['answer'],h,f
    def close(self):
        for c in self.conns:
            try:c.send(None)
            except (BrokenPipeError,EOFError):pass
        for p in self.procs:p.wait()

def vector(f,h,q,candidate,chunks):
    import numpy as np
    from systems.b138_state_aware_cascade.signals import pack
    h=np.asarray(h,dtype=float);h=h/max(np.linalg.norm(h),1e-8)
    return np.r_[f,pack(np.zeros(25),h,q,candidate,chunks)[25:38],h]

def configure(head):
    import systems.b144_primary_aligned_controller.runtime as runtime
    runtime.pack=vector
    runtime.predict=lambda model,x,kind:model.predict(x[:,head['columns']])
    early={'profile':head['profile'],'prefix':head['reference_prefix'],'model':head['model'],'kind':'cached_semantic','margin':head['margin'] if head['enabled'] else float('inf')}
    return runtime,early,{'enabled':False}

def execute(pair,head,r,index,mode):
    import numpy as np
    from systems.b139_shared_prefix_controller.run import DIRECT,context
    from systems.b136_text_only_rag.run import SYSTEM as TEXT
    runtime,early,join=configure(head)
    if mode=='fusion_control':
        other={**head,'profile':'fusion','reference_prefix':'visual'};runtime,first,last=configure(other);value=runtime.execute(pair,first,last,r,index,'always_reference');value['cached_probe_forwards']=0;return value
    if mode=='text_512':
        start=time.perf_counter();chunks=index.retrieve(r['question']);trace=[];pair.flag[0]=0;pair.send(0,TEXT,'Question: '+r['question']+'\n\nRetrieved text chunks:\n'+context(chunks));raw=pair.recv(0,'text_512',trace)[0];elapsed=time.perf_counter()-start
        return {'answer':raw.strip(),'profile':'text_512','exit_stage':'single_reader','answer_ready_seconds':elapsed,'response_seconds':elapsed,'service_seconds':elapsed,'gpu_seconds':sum(v['generation_gpu_seconds'] for v in trace),'calls_started':1,'gate_seconds':0.,'cached_probe_forwards':0,'trace':trace,'active_gpu_replicas':1}
    if mode!='adaptive' or head['prefix']=='reference_prefix':
        value=runtime.execute(pair,early,join,r,index,mode);value['cached_probe_forwards']=sum(v.get('probe_gpu_seconds',0)>0 for v in value['trace']);return value
    start=time.perf_counter();chunks=index.retrieve(r['question']);trace=[];prefix=head['prefix'];reader_kind=head.get('reader_kind',prefix);system=head.get('draft_system',DIRECT if reader_kind=='direct' else TEXT);user='Question: '+r['question']+('' if reader_kind=='direct' else '\n\nRetrieved text chunks:\n'+context(chunks));pair.flag[0]=0
    pair.send_probe(system,user,r['candidate_pages'] if reader_kind=='direct' else None,cap=head.get('draft_cap',512),reject_at_cap=head.get('reject_at_cap',False),abstention_marker=head.get('abstention_marker'));raw,h,f=pair.recv(0,'cheap_'+prefix,trace);candidate=trace[0].get('candidate_answer',raw);tick=time.perf_counter();x=vector(f,h,r['question'],candidate,chunks);score=float(head['model'].predict(x[None,head['columns']])[0]);accept=bool(head['enabled'] and candidate.strip() and not trace[0].get('probe_skipped') and score>=head['margin']);gate=time.perf_counter()-tick;prefix_gpu=sum(v['generation_gpu_seconds']+v.get('feature_gpu_seconds',0.) for v in trace)
    if accept:
        elapsed=time.perf_counter()-start
        return {'answer':candidate,'profile':head['profile'],'exit_stage':'cheap_'+prefix,'answer_ready_seconds':elapsed,'response_seconds':elapsed,'service_seconds':elapsed,'gpu_seconds':prefix_gpu,'calls_started':1,'cached_probe_forwards':1,'gate_seconds':gate,'early_score':score,'trace':trace,'true_parallel_execution':False,'two_gpu_replicas_for_all_modes':True,'first_answer':candidate}
    value=runtime.execute(pair,early,join,r,index,'always_reference');elapsed=time.perf_counter()-start;value.update(response_seconds=elapsed,service_seconds=elapsed,answer_ready_seconds=elapsed,gpu_seconds=value['gpu_seconds']+prefix_gpu,calls_started=value['calls_started']+1,cached_probe_forwards=1,gate_seconds=gate,early_score=score,trace=trace+value['trace'],cheap_prefix_rejected=True);return value

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model');p.add_argument('--worker-fd',type=int);p.add_argument('--flag-fd',type=int);p.add_argument('--gpus');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=32);p.add_argument('--calibration',action='store_true');p.add_argument('--calibration-count',type=int,default=24);p.add_argument('--calibration-policy-bank',action='store_true');p.add_argument('--controller-root');p.add_argument('--policy-adapter');p.add_argument('--calibration-bank-only',action='store_true');a=p.parse_args()
    if a.worker_fd is not None:return worker(a)
    import joblib
    from systems.b139_shared_prefix_controller.run import ROOT,EXP,bm,atomic
    here=Path(a.controller_root) if a.controller_root else ROOT/'experiments/b146_cached_confidence_probe';assert (here/'frozen/READY.json').exists()
    assert not a.calibration_bank_only or (a.calibration and a.calibration_policy_bank)
    if not a.calibration:
        assert (here/'frozen/FINAL_FREEZE.json').exists(),'Measured calibration selection must precede new confirmation answers'
        frozen=json.loads((here/'frozen/FINAL_FREEZE.json').read_text());assert hashlib.sha256((here/'frozen'/a.family/'deployment.joblib').read_bytes()).hexdigest()==frozen['models'][a.family]['deployment_head_sha256'];assert hashlib.sha256((here/'native_confirmation/generation.jsonl').read_bytes()).hexdigest()==frozen['native_confirmation_generation_sha256'];assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==frozen['runtime_code_sha256']
        for path,digest in frozen.get('serving_artifact_sha256',{}).items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,('Serving artifact changed after freeze',path)
    head=joblib.load(here/'frozen'/a.family/('selected.joblib' if a.calibration else 'deployment.joblib'));bank={}
    policy_prefixes=head.get('policy_prefixes',['direct','text','reference_prefix'])
    if a.calibration_policy_bank:
        assert a.calibration
        for prefix in policy_prefixes:
            h=joblib.load(here/'frozen'/a.family/(prefix+'.joblib'));h['enabled']=h['selection']['calibration_accepted']>0;bank['adaptive_'+prefix]=h
    if a.calibration:rows=[r for r in map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()) if r['cascade_split']=='calibration'];corpus=EXP/'natural_transfer/corpus'
    else:rows=list(map(json.loads,(here/'native_confirmation/generation.jsonl').read_text().splitlines()));corpus=here/'native_confirmation/corpus'
    rows=sorted(rows,key=lambda r:hashlib.sha256(('b146-native-serving-v1'+r['id']).encode()).hexdigest())
    if a.calibration:rows=rows[:a.calibration_count]
    rows=rows[a.shard_index::a.num_shards];dest=here/('calibration_serving' if a.calibration else 'confirmation')/'timing'/a.family;rows=[r for r in rows if not (dest/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists()]
    if not rows:return
    bm.CHUNKS=corpus;index=bm.BM25('all');pair=ProbePair(a.family,a.model,list(map(int,a.gpus.split(','))),head['reference_prefix'],head.get('adapter_path'))
    try:
        for pages in [rows[0]['candidate_pages'],None]:
            for actor in [0,1]:pair.send(actor,'','Reply OK.',pages,1)
            for actor in [0,1]:pair.recv(actor,'excluded_warmup',[])
        for r in rows:
            modes=['always_reference',*(list(bank) if bank else ['adaptive']),'direct_512','text_512']
            if head['profile']!='fusion':modes.append('fusion_control')
            if a.calibration_bank_only:modes=['always_reference',*list(bank)]
            shift=int(hashlib.sha256(r['id'].encode()).hexdigest()[:8],16)%len(modes);modes=modes[shift:]+modes[:shift];v={'id':r['id'],'family':a.family,'order':modes,'warmup_excluded':True,'gpu_masks':pair.masks,'controller_sha256':hashlib.sha256((here/'frozen'/a.family/'selected.joblib').read_bytes()).hexdigest(),'references_used_by_generation':False}
            for mode in modes:v[mode]=execute(pair,bank[mode],r,index,'adaptive') if mode in bank else execute(pair,head,r,index,mode)
            if bank:
                v['calibration_only_activation_override']='Safe calibrated thresholds exercised even when the solver-only timing forecast is below 5%; final deployment placement is selected from measured calibration costs, never confirmation outcomes.';v['policy_bank_sha256']={prefix:hashlib.sha256((here/'frozen'/a.family/(prefix+'.joblib')).read_bytes()).hexdigest() for prefix in policy_prefixes}
            if head['profile']=='fusion':v['fusion_control']={**v['always_reference'],'alias_of':'always_reference: identical VisDoM fusion policy and native measurement'}
            atomic(dest/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json'),v);print(json.dumps({'id':r['id'],'family':a.family,'done':True}),flush=True)
    finally:pair.close()
if __name__=='__main__':main()
