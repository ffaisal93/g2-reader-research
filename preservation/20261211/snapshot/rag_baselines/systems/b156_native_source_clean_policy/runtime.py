"""Early source-supported decision with real cancellation and charged overlap."""
import argparse, hashlib, json, mmap, os, socket, subprocess, sys, time
from multiprocessing.connection import Connection, wait
from systems.b139_shared_prefix_controller.run import (ROOT,DIRECT,context,answer,PROMPTS,TEXT_SYSTEM,
    SOLVER,BASE_SYSTEM,VISUAL_PRIORITY_SYSTEM,parse_page_ids,reader_prompt,GENERIC_QA_PROMPT,
    extract_sections,combine_prompt,final_answer,bm,atomic)
from systems.b156_native_source_clean_policy.reserve import HERE

def worker(a):
    import torch
    from systems.b151_evidence_value_policy.reader import ValueReader
    from systems.b156_native_source_clean_policy.train import encoded,probability
    flag=mmap.mmap(a.flag_fd,1);conn=Connection(a.worker_fd)
    class Cancel:
        def is_set(self):return flag[0]!=0
    assert torch.cuda.device_count()==1
    reader=ValueReader(a.family,a.model,a.adapter)
    conn.send(dict(ready=True,mask=os.environ['HIP_VISIBLE_DEVICES']))
    while True:
        cmd=conn.recv()
        if cmd is None:break
        try:
            if cmd.pop('policy',False):
                tick=time.perf_counter();reader.set_policy(True)
                try:v=probability(reader,encoded(reader,cmd))
                finally:reader.set_policy(False)
                value=dict(answer='A' if v['logit_margin']>=0 else 'B',policy_score=v['logit_margin'],
                    input_tokens=v['input_tokens'],output_tokens=0,generation_gpu_seconds=v['gpu_seconds'],
                    feature_gpu_seconds=0.,wall_seconds=time.perf_counter()-tick,classification_forward_only=True,
                    reading_base_modules_restored=not reader._policy_active,score_definition=v['score_definition'])
                result=(value,None,None)
            else:
                cancel=cmd.pop('cancellable',False)
                result=reader.generate(**cmd,cancel_event=Cancel() if cancel else None)
            conn.send(dict(value=result))
        except Exception as e:
            conn.send(dict(error=repr(e)));raise

class EarlyPair:
    def __init__(self,family,model,gpus,adapter=None,worker_module='systems.b156_native_source_clean_policy.runtime',extra_worker_args=()):
        self.flag_fd=os.memfd_create('b155_cancel');os.ftruncate(self.flag_fd,1)
        self.flag=mmap.mmap(self.flag_fd,1);self.conns=[];self.procs=[];self.masks=[]
        for gpu in gpus:
            p,c=socket.socketpair();fd=c.fileno();env={**os.environ,'HIP_VISIBLE_DEVICES':str(gpu)}
            env.pop('ROCR_VISIBLE_DEVICES',None)
            for key in ['MIOPEN_USER_DB_PATH','MIOPEN_CUSTOM_CACHE_DIR','TRITON_CACHE_DIR']:
                env[key]=env.get(key,os.environ.get('TMPDIR','/tmp'))+'/actor_'+str(gpu);os.makedirs(env[key],exist_ok=True)
            args=[sys.executable,'-m',worker_module,'--family',family,
                  '--worker-fd',str(fd),'--flag-fd',str(self.flag_fd)]
            if model:args+=['--model',model]
            if adapter:args+=['--adapter',str(adapter)]
            args+=list(extra_worker_args)
            self.procs.append(subprocess.Popen(args,env=env,pass_fds=(fd,self.flag_fd)))
            c.close();self.conns.append(Connection(p.detach()))
        for c in self.conns:
            v=c.recv();assert v.get('ready'),v;self.masks.append(v['mask'])
        assert len(set(self.masks))==2
    def send(self,actor,system,user,pages=None,cap=512,features=False,cancellable=False):
        assert not features
        self.conns[actor].send(dict(system=system,user=user,pages=pages,cap=cap,features=False,cancellable=cancellable))
    def decide(self,actor,row,draft):
        self.conns[actor].send(dict(policy=True,id=row['id'],question=row['question'],draft=draft,policy_chunks=row['policy_chunks']))
    def recv(self,actor,name,trace):
        v=self.conns[actor].recv()
        if 'error' in v:raise RuntimeError(v['error'])
        value,h,u=v['value'];trace.append(dict(stage=name,actor=actor,**value));return value['answer'],h,u
    def close(self):
        for c in self.conns:
            try:c.send(None)
            except (BrokenPipeError,EOFError):pass
        for p in self.procs:p.wait()
        for c in self.conns:c.close()
        self.flag.close();os.close(self.flag_fd)

def execute(pair,head,r,index,mode):
    start=time.perf_counter();pair.flag[0]=0;trace=[];gate_seconds=0.;scores={}
    adaptive=mode=='adaptive';profile=head['profile'];roots={};root_ready={};selected_root=None
    chunks=index.retrieve(r['question'])
    needs_source_forward=adaptive and head.get('feature_kind')!='metadata'
    if needs_source_forward:
        from systems.b156_native_source_clean_policy.native import retrieve_chunks
        policy_chunks=retrieve_chunks(index,r['question'],{p['document_id'] for p in r['candidate_pages']})
        assert policy_chunks==r['policy_chunks']
    done={};running={}
    if profile=='fusion':deps={'visual':set(),'text':set()};priority=['visual','text']
    else:deps={'prefix':set(),'search':set(),'locate':{'search'},'ground':{'locate'},'text':{'search'}};priority=['prefix','search','locate','ground','text']
    def node(task):
        if profile=='fusion' and task in ['visual','text']:return task
        return 'direct' if task=='prefix' else None
    def ids():return parse_page_ids(done['locate'],[p['id'] for p in r['candidate_pages']]) or [p['id'] for p in r['candidate_pages']]
    def spec(task):
        if task=='visual':return '',reader_prompt(r['question'],GENERIC_QA_PROMPT,'visual'),r['candidate_pages'],512
        if task=='prefix':return DIRECT,'Question: '+r['question'],r['candidate_pages'],256
        if task=='search':return PROMPTS['search'],'Original question: '+r['question'],None,160
        if task=='locate':return PROMPTS['locate'],'Original question: '+r['question']+'\nEvidence request: '+done['search'],r['candidate_pages'],192
        if task=='ground':return PROMPTS['ground'],'Question: '+r['question'],[p for p in r['candidate_pages'] if p['id'] in ids()],320
        if task=='text':
            if profile=='fusion':return '',reader_prompt(r['question'],GENERIC_QA_PROMPT,'text',context(chunks)),None,512
            return TEXT_SYSTEM,'Original question:\n'+r['question']+'\n\nEvidence request generated by B82 SEARCH:\n'+done['search']+'\n\nRetrieved chunks:\n'+context(index.retrieve(done['search'])),None,512
        raise ValueError(task)
    def dispatch():
        for actor in [0,1]:
            if actor in running:continue
            ready=[t for t in priority if t in deps and t not in done and t not in running.values() and deps[t]<=set(done)]
            if ready:
                task=ready[0];system,user,pages,cap=spec(task)
                cancellable=adaptive and (profile=='fusion' or task!='prefix')
                pair.send(actor,system,user,pages,cap,cancellable=cancellable);running[actor]=task
    def result(value,stage,answer_ready):
        elapsed=time.perf_counter()-start
        return dict(answer=value.strip(),profile=profile,exit_stage=stage,answer_ready_seconds=answer_ready,
            response_seconds=elapsed,service_seconds=elapsed,gpu_seconds=sum(v['generation_gpu_seconds']+v.get('feature_gpu_seconds',0.) for v in trace),
            calls_started=sum(not v.get('classification_forward_only',False) for v in trace),
            policy_forwards=sum(v.get('classification_forward_only',False) and not v.get('no_additional_model_forward',False) for v in trace),gate_seconds=gate_seconds,
            root_scores=scores,selected_root=selected_root,candidate_answers=roots,
            root_answer_ready_seconds=root_ready,trace=trace,true_parallel_execution=True,
            two_gpu_replicas_for_all_modes=True,first_answer=roots.get('visual' if profile=='fusion' else 'direct'),
            scheduler='Identical reader DAG; check an enabled answer root when it completes; visual wins a simultaneous-ready tie.',
            cancelled_work_drained_and_charged=True,source_aligned_policy_retrieval_charged=needs_source_forward)
    while set(done)!=set(deps):
        dispatch();available=wait([pair.conns[a] for a in running])
        actors=sorted([a for a in running if pair.conns[a] in available],key=lambda a:running[a] not in ['prefix','visual'])
        for actor in actors:
            task=running.pop(actor);raw,_,_=pair.recv(actor,task,trace);done[task]=raw
            root=node(task)
            if root is None:continue
            candidate=raw if root=='direct' else extract_sections(raw)['Answer'];roots[root]=candidate
            root_ready[root]=time.perf_counter()-start
            policy=head.get('nodes',{}).get(root,{'enabled':False})
            if adaptive and policy['enabled'] and candidate.strip():
                # Text must be checked against the passages it actually read,
                # including useful documents missed by visual retrieval.
                supported_row=dict(r,policy_chunks=chunks) if root=='text' else r
                tick=time.perf_counter()
                if hasattr(pair,'decide_root'):pair.decide_root(actor,supported_row,candidate,root,trace[-1])
                else:pair.decide(actor,supported_row,candidate)
                pair.recv(actor,'policy_'+root,trace)
                scores[root]=trace[-1]['policy_score'];gate_seconds+=time.perf_counter()-tick
                if scores[root]>=policy['margin']:
                    ready=time.perf_counter()-start;selected_root=root;pair.flag[0]=1
                    for other,other_task in list(running.items()):pair.recv(other,'cancelled_'+other_task,trace)
                    return result(candidate,'early_'+root,ready)
    if adaptive and head.get('late',{}).get('enabled'):
        tick=time.perf_counter()
        chosen,checks=pair.decide_late(r,roots,done,trace,head['late'])
        trace.extend(checks);gate_seconds+=time.perf_counter()-tick
        for check in checks:scores['late:'+check['root']]=check['policy_score']
        if chosen is not None:
            selected_root=chosen
            return result(roots[chosen],'late_'+chosen,time.perf_counter()-start)
    if profile=='fusion':
        system='';user=combine_prompt(r['question'],extract_sections(done['visual']),extract_sections(done['text']));cap=1000
    else:
        system=SOLVER;user='Original question:\n'+r['question']+'\n\nDirect visual answer draft:\n'+roots['direct']+'\n\nGrounded evidence note:\n'+done['ground']+'\n\nTextual evidence note:\n'+done['text'];cap=512
    pair.send(0,system,user,cap=cap);raw=pair.recv(0,'solve',trace)[0]
    return result(final_answer(raw) if profile=='fusion' else answer(raw),'full',time.perf_counter()-start)

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model');p.add_argument('--adapter')
    p.add_argument('--worker-fd',type=int);p.add_argument('--flag-fd',type=int)
    a=p.parse_args()
    if a.worker_fd is None:raise ValueError('Use a measured-serving entry point')
    worker(a)

if __name__=='__main__':main()
