"""Serving concurrency with serialized native critic access and per-source RoPE state."""
import argparse
import copy
import json
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from systems.b330_scope_deployment.audit import HERE,FAMILIES,read,atomic,sha
from systems.b330_scope_deployment.collect import clean


def make_pair(family,model,endpoint):
    from systems.b328_compiled_source_policy.serve import Pair
    from systems.b329_split_vllm_critic.run import Split,make_critic,source_prefill
    class ConcurrentPair(Split,Pair):
        def ropes(self):
            return {n:copy.deepcopy(m.rope_deltas) for n,m in self.root.model.named_modules() if hasattr(m,'rope_deltas')}

        def restore_ropes(self,values):
            modules=dict(self.root.model.named_modules())
            for n,v in values.items():modules[n].rope_deltas=copy.deepcopy(v)

        def prefill(self,row):
            with self.hf_lock:
                state,cost=source_prefill(self.root,row,self.adapted)
                state['_request_rope_deltas']=self.ropes()
                return state,cost

        def joint(self,row,snapshot):
            from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
            from systems.b139_shared_prefix_controller.run import context
            pending=self.cache_pool.submit(self.prefill,row) if snapshot else None
            result=self.call(0,'joint',VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'])
            if pending is None:return result,None
            state,cost=pending.result();result['critic_source_prefill']=cost
            result['generation_gpu_seconds']=cost['gpu_seconds'];return result,state

        def verify(self,state,question,text,stage):
            with self.hf_lock:
                previous=self.ropes()
                try:
                    self.restore_ropes(state['_request_rope_deltas'])
                    return super().verify(state,question,text,stage)
                finally:self.restore_ropes(previous)
    pair=make_critic(family,model);pair.__class__=ConcurrentPair;pair.endpoint=endpoint
    pair.pool.shutdown();pair.pool=ThreadPoolExecutor(max_workers=20)
    pair.cache_pool=ThreadPoolExecutor(max_workers=1);pair.hf_lock=threading.RLock()
    return pair


def collect(a):
    import numpy as np
    family=FAMILIES[a.task%3]
    output=HERE/'concurrency'/family/('replicate'+str(a.worker))
    assert (HERE/'FROZEN_SERVING.json').exists()
    frozen=json.loads((HERE/'FROZEN_SERVING.json').read_text())
    from systems.b330_scope_deployment.audit import ROOT
    for p,v in frozen['code_sha256'].items():assert sha(ROOT/p)==v,p
    rows=read(HERE/'BALANCED_INPUTS.jsonl')
    rows=[r for d in sorted({r['dataset'] for r in rows}) for r in [v for v in rows if v['dataset']==d][:2]]
    assert len(rows)==10
    pair=make_pair(family,a.model,a.endpoint);pair.cache_salt='330concurrent:technical:'+family
    # Actual source-cache A/B/A interleaving: compare both heads and ranking,
    # before permitting multi-question use of the shared critic.
    states=[];serial=[]
    for row in rows[:2]:
        state,_=pair.prefill(row);states.append(state)
        serial.append(pair.verify(state,row['question'],'No answer established.','technical'))
    errors=[]
    for i in [1,0,1,0]:
        v=pair.verify(states[i],rows[i]['question'],'No answer established.','technical')
        errors.append(max(float(np.max(np.abs(np.array(v['quality_probabilities'])-serial[i]['quality_probabilities']))),abs(v['ranking_score']-serial[i]['ranking_score'])))
    del states,state
    gate=dict(family=family,max_score_error=max(errors),passed=max(errors)<1e-5,critic_state_interleaving=True,
        model_weights_and_policy_unchanged=True,host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'))
    atomic(output/'TECHNICAL.json',gate)
    assert gate['passed'],'Concurrent critic state isolation failed; no throughput claim.'
    pair.cache_salt='330concurrent:warm:'+family
    pair.execute_policy(rows[0]);pair.fusion(rows[0])
    for concurrency in ([1,4,8] if a.worker%2==0 else [8,4,1]):
        for mode in (['compiled','fusion'] if concurrency!=4 else ['fusion','compiled']):
            # One immutable nonce per batch: no race on shared cache_salt.
            pair.cache_salt='330concurrent:measured:'+family+':'+str(concurrency)+':'+mode
            def run(row):
                tick=time.perf_counter();result=clean(pair.execute_policy(row) if mode=='compiled' else pair.fusion(row))
                return dict(id=row['id'],dataset=row['dataset'],result=result,service_seconds=time.perf_counter()-tick)
            tick=time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:values=list(pool.map(run,rows))
            seconds=time.perf_counter()-tick
            atomic(output/(str(concurrency)+'_'+mode+'.json'),dict(family=family,concurrency=concurrency,mode=mode,n=len(rows),
                elapsed_seconds=seconds,completed_questions_per_second=len(rows)/seconds,mean_service_seconds=float(np.mean([v['service_seconds'] for v in values])),
                values=values,one_generator_one_critic_gpu=True,critic_prefill_and_scoring_serialized=True,
                source_specific_rope_state_restored=True,batch_salt_constant=True,quality_not_yet_graded=True,
                short_fixed_cohort_not_steady_state_production_capacity=True,host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID')))
    pair.pool.shutdown();pair.cache_pool.shutdown()


def report():
    import numpy as np
    dest=HERE/'concurrency/teacher';graded=all((dest/('COMPLETE_'+str(i)+'.json')).exists() for i in range(4))
    mapping=json.loads((dest/'PRIMARY_MAP.json').read_text()) if graded else {};summary={}
    lines=['# Concurrent serving check','',
        'Ten fixed questions (two per dataset), repeated on four independent generator/critic pairs per model. The four pairs share a node; these are repeated trials, not 40 distinct questions or a production capacity estimate. HF source-prefill and critic access are serialized and per-source positional state is restored.',
        '', '| Model | Concurrent questions | Method | Completed trials | Mean questions/s per pair | Mean service s | Avg3 |',
        '|---|---:|---|---:|---:|---:|---:|']
    for family in FAMILIES:
        summary[family]={}
        for c in [1,4,8]:
            for mode in ['compiled','fusion']:
                trials=[];grades=[];services=[]
                for replicate in range(4):
                    p=HERE/'concurrency'/family/('replicate'+str(replicate))/(str(c)+'_'+mode+'.json')
                    if not p.exists():continue
                    r=json.loads(p.read_text());trials.append(r['completed_questions_per_second']);services += [v['service_seconds'] for v in r['values']]
                    if graded:
                        for v in r['values']:
                            uid=mapping['split::'+family+'::'+mode+'_c'+str(c)+'_r'+str(replicate)+'::'+v['id']]
                            grades.append(json.loads((dest/'primary'/(uid+'.json')).read_text())['judge'])
                if not trials:continue
                value=dict(replicates=len(trials),distinct_questions=10,mean_questions_per_second=float(np.mean(trials)),
                    mean_service_seconds=float(np.mean(services)),median_service_seconds=float(np.median(services)),p95_service_seconds=float(np.percentile(services,95)))
                if graded:
                    value['quality']={k:100*sum(g[k] for g in grades)/len(grades) for k in ['correct','factually_correct','complete']}
                    value['quality']['avg3']=sum(value['quality'].values())/3
                summary[family][str(c)+'_'+mode]=value
                quality=f"{value['quality']['avg3']:.2f}" if graded else 'pending'
                lines.append(f"| {family} | {c} | {mode} | {len(trials)} | {value['mean_questions_per_second']:.4f} | {value['mean_service_seconds']:.3f} | {quality} |")
    lines += ['','Service time includes critic-lock waiting and generator queuing after a request starts in the bounded client pool. Fusion requires only one generator GPU; the resident critic is idle for fusion. SCOPE-C requires both GPUs. Compare this resource difference before making a cost claim. All measured answers require anonymous quality labels; unchanged weights do not guarantee unchanged generations under batching.']
    atomic(HERE/'concurrency/RESULTS.json',dict(models=summary,all_quality_graded=graded,not_a_production_capacity_estimate=True))
    (HERE/'concurrency/REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report',action='store_true');p.add_argument('--task',type=int);p.add_argument('--worker',type=int);p.add_argument('--model');p.add_argument('--endpoint');a=p.parse_args();report() if a.report else collect(a)
