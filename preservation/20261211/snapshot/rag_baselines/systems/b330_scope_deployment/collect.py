"""Actual balanced backend comparison, with frozen source-aware decisions."""
import argparse
import ast
import hashlib
import json
import os
import random
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from systems.b330_scope_deployment.audit import HERE,ROOT,POLICY,FAMILIES,read,atomic,sha


def row_for(task,worker):return read(HERE/'BALANCED_INPUTS.jsonl')[4*(task//3)+worker]
def stem(row):return hashlib.sha256(row['id'].encode()).hexdigest()+'.json'


def closed(family,row):
    values=[]
    for backend in ['native','split']:
        p=HERE/'balanced'/backend/family/stem(row)
        if not p.exists():return False
        r=json.loads(p.read_text())
        if not r.get('complete'):return False
        values.append(r)
    return values[0]['job']==values[1]['job'] and values[0]['host']==values[1]['host']


def make_pair(family,model,backend,endpoint):
    from systems.b328_compiled_source_policy.serve import Pair
    if backend=='native':return Pair(family,model)
    from systems.b329_split_vllm_critic.run import Split,make_critic
    pair=make_critic(family,model)
    pair.__class__=type('FrozenAlignedSplitPair',(Split,Pair),{})
    pair.endpoint=endpoint;pair.cache_pool=ThreadPoolExecutor(max_workers=1)
    return pair


def clean(value):
    for t in value['trace']:t.pop('hidden',None)
    value['cuda_busy_time_comparable_across_backends']=False
    value['allocated_two_gpu_seconds']=2*value['wall_seconds']
    value['two_gpu_allocation_not_standalone_fusion_resource_requirement']=True
    return value


def freeze():
    assert not (HERE/'FROZEN_SERVING.json').exists()
    for worker in [0,1,3]:
        r=json.loads((HERE/'alignment'/('worker'+str(worker)+'.json')).read_text())
        assert r['accepted'] and len(r['results'])==20,(worker,r.get('accepted'))
    proto=json.loads((HERE/'PREPARATION.json').read_text())
    assert sha(POLICY/'FROZEN.json')==proto['frozen_scope_c_sha256']
    assert sha(HERE/'BALANCED_INPUTS.jsonl')==proto['balanced_input_sha256']
    data=read(HERE/'BALANCED_INPUTS.jsonl')
    assert len(data)==100
    counts={d:sum(r['dataset']==d for r in data) for d in {r['dataset'] for r in data}}
    assert set(counts.values())=={20}
    profile=dict(dtype='bfloat16',thinking=False,greedy=True,max_model_len=32768,image_pixel_cap=1003520,
        vllm_eager=True,kernel_caches='Job-local /tmp (no container/model extraction), seeded compiled kernels only; no completed-answer KV cache reuse.',role_caps='Unchanged SCOPE-C roles; structured readers512, fusion1000; no increased output budgets.',
        profiles={'q3':dict(max_num_seqs=4,prefix_caching=True),
                  'q35':dict(max_num_seqs=1,prefix_caching=False),
                  'gemma4_e4b':dict(max_num_seqs=4,prefix_caching=True,native_system_template_whitespace_aligned=True,
                     generator_overlay='Transformers5.14.1/tokenizers0.22.2; native critic environment unchanged')})
    sources=list((ROOT/'systems/b330_scope_deployment').glob('*.py'))+list((HERE/'frontier').glob('*'))
    # Freeze the actual local import closure, including cached-source preparation.
    pending=[p for p in sources if p.suffix=='.py'];seen=set(sources)
    while pending:
        for node in ast.walk(ast.parse(pending.pop().read_text())):
            names=[v.name for v in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                if not name.startswith('systems.'):continue
                target=ROOT.joinpath(*name.split('.'));py=target.with_suffix('.py')
                candidates=[py] if py.exists() else list(target.glob('*.py')) if target.is_dir() else []
                for candidate in candidates:
                    if candidate not in seen:seen.add(candidate);pending.append(candidate);sources.append(candidate)
    atomic(HERE/'FROZEN_SERVING.json',dict(unix=time.time(),source_policy_sha256=sha(POLICY/'FROZEN.json'),
        balanced_inputs_sha256=sha(HERE/'BALANCED_INPUTS.jsonl'),dataset_counts=counts,profile=profile,
        backend_order='Each dataset has10 native-first and10 split-first cases; fixed worker parity before outcomes.',
        method_order='Fixed family/question hash, identical across backends; both compiled and fusion warmed per input.',
        metrics='Strict/factual/complete/Avg3; mean/median/p95 latency; generated tokens and two-GPU allocated request seconds. No CUDA-busy/energy inference from HTTP duration.',
        expansion_gate='Operational gate, not population noninferiority proof: every family split Avg3>=native Avg3, each quality flag rate no more than2pp below native, split mean latency<native. Report comparison with vLLM fusion separately; no test-time policy retuning.',
        full_if_pass='All2271 actual split SCOPE-C and vLLM fusion per model, frozen settings; original native quality remains a separately labelled cached-output reference.',
        max_jobs=20,training_or_threshold_updates=False,
        code_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources if p.is_file()}))


def collect(a):
    family=FAMILIES[a.task%3];row=row_for(a.task,a.worker)
    if closed(family,row):return
    protocol=json.loads((HERE/'FROZEN_SERVING.json').read_text())
    assert sha(POLICY/'FROZEN.json')==protocol['source_policy_sha256']
    assert sha(HERE/'BALANCED_INPUTS.jsonl')==protocol['balanced_inputs_sha256']
    for name,checksum in protocol['code_sha256'].items():
        assert sha(ROOT/name)==checksum,('Frozen execution code changed',name)
    path=HERE/'balanced'/a.backend/family/stem(row)
    if path.exists():
        old=json.loads(path.read_text())
        if old.get('complete') and old['job']==os.environ.get('SLURM_JOB_ID'):return
        atomic(HERE/'balanced/interrupted'/a.backend/family/(path.stem+'_'+str(old['job'])+'.json'),old)
    pair=make_pair(family,a.model,a.backend,a.endpoint)
    def execute(name,label):
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-150:raise TimeoutError('Insufficient time for a complete paired acquisition.')
        pair.cache_salt='330:'+label+':'+family+':'+row['id']+':'+name
        return clean(pair.execute_policy(row) if name=='compiled' else pair.fusion(row))
    warm={name:execute(name,'warm') for name in ['compiled','fusion']}
    order=['compiled','fusion'];random.Random('330::'+family+'::'+row['id']).shuffle(order)
    modes={name:execute(name,'measured') for name in order}
    atomic(path,dict(id=row['id'],dataset=row['dataset'],family=family,backend=a.backend,complete=True,
        question=row['question'],order=order,backend_order='native_first' if a.worker%2==0 else 'split_first',
        modes=modes,warmup=warm,repeatability={k:modes[k]['answer']==warm[k]['answer'] for k in order},
        host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'),array_job=os.environ.get('SLURM_ARRAY_JOB_ID'),
        frozen_serving_sha256=sha(HERE/'FROZEN_SERVING.json'),no_online_reference_or_teacher=True,
        cross_backend_cuda_event_costs_not_comparable=True))
    pair.pool.shutdown()
    if hasattr(pair,'cache_pool'):pair.cache_pool.shutdown()
    print(json.dumps(dict(id=row['id'],family=family,backend=a.backend,complete=True)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze','done','collect']);p.add_argument('--task',type=int);p.add_argument('--worker',type=int);p.add_argument('--backend',choices=['native','split']);p.add_argument('--model');p.add_argument('--endpoint');a=p.parse_args()
    if a.phase=='freeze':freeze()
    elif a.phase=='done':raise SystemExit(0 if closed(FAMILIES[a.task%3],row_for(a.task,a.worker)) else 1)
    else:collect(a)
