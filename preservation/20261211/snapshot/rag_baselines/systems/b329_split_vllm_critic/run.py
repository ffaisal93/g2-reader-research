"""Frozen SCOPE-C backend port; technical gates precede any quality claim."""
import argparse
import gc
import hashlib
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from systems.b328_compiled_source_policy.policy import ROOT, HERE as POLICY, sha, FAMILIES
from systems.b323_drvt_completion.run import read, atomic

HERE = ROOT/'experiments/b329_split_vllm_critic'


def source_prefill(reader, row, adapted):
    """Reuse the exact original generation preparation, discarding one token.

    This initial port deliberately uses HF generate(cap=1) rather than inventing
    a different multimodal prefill. Its single discarded token and cache copy
    remain charged. No generated answer history enters the retained cache.
    """
    import torch
    from systems.b276_unanchored_cached_choice.run import capture
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    original = reader.generate

    def one_token(system, user, pages=None, **kwargs):
        kwargs['cap'] = 1
        return original(system, user, pages, **kwargs)

    reader.generate = one_token
    tick = time.perf_counter()
    try:
        with torch.cuda.device(0), adapted.disable_adapter():
            value, history, state = capture(reader, VISUAL_PRIORITY,
                'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']), row['candidate_pages'])
            del history
    finally:
        reader.generate = original
    return state, dict(stage='critic_source_prefill', wall_seconds=time.perf_counter()-tick,
        gpu_seconds=value['generation_gpu_seconds'], discarded_prefill_tokens=value['output_tokens'],
        no_candidate_generation_history=True, separate_source_encoding_charged=True)


def make_critic(family, model):
    import torch
    from peft import PeftModel
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b328_compiled_source_policy.serve import Pair
    pair = Pair.__new__(Pair)
    pair.family = family
    frozen = json.loads((POLICY/'FROZEN.json').read_text())
    for name, key in [(family+'.json','source_config_sha256'), (family+'_policy.json','policy_sha256')]:
        assert sha(POLICY/'frozen'/name) == frozen['policies'][family][key]
    pair.config = json.loads((POLICY/'frozen'/(family+'.json')).read_text())
    pair.policy = json.loads((POLICY/'frozen'/(family+'_policy.json')).read_text())
    for key, checksum, tail in [('adapter','adapter_sha256','adapter_model.safetensors'),
            ('absolute_head','absolute_sha256',None),('ranking_head','ranking_sha256',None)]:
        path = Path(pair.config[key]); path = path/tail if tail else path
        assert sha(path) == pair.config[checksum]
    with torch.cuda.device(0):
        pair.root = Reader(family, model)
        pair.adapted = PeftModel.from_pretrained(pair.root.model, pair.config['adapter'], is_trainable=False).eval()
        pair.adapted.requires_grad_(False)
        v = torch.load(pair.config['absolute_head'],map_location='cuda',weights_only=True)
        pair.head = torch.nn.Linear(v['weight'].shape[1],3,device='cuda',dtype=v['weight'].dtype)
        pair.head.load_state_dict(v); pair.head.eval().requires_grad_(False)
        pair.rank = torch.load(pair.config['ranking_head'],map_location='cuda',weights_only=True)
    pair.pool = ThreadPoolExecutor(max_workers=2)
    pair.graphs = []; pair.retriever = None
    return pair


def prepare():
    assert not (HERE/'PROTOCOL.json').exists()
    HERE.mkdir(parents=True,exist_ok=True)
    for folder in ['frontier','logs','technical','native','split','teacher']:
        (HERE/folder).mkdir(exist_ok=True)
    # Predetermined first eight entries of an existing outcome-independent panel.
    rows = read(POLICY/'target_cost/INPUTS.jsonl')[:8]
    rows = [{k:r[k] for k in ['id','dataset','question','candidate_pages','policy_chunks']} for r in rows]
    (HERE/'INPUTS.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    atomic(HERE/'PROTOCOL.json',dict(frozen_scope_c_sha256=sha(POLICY/'FROZEN.json'),
        inputs_sha256=sha(HERE/'INPUTS.jsonl'), n_per_model=8, families=FAMILIES,
        selection='First8 pre-existing B328 fixed cost-panel entries, chosen without inspecting outcomes; technical gate uses first4.',
        training_or_recalibration=False, weights_prompts_thresholds_fixed=True,
        step1='Standalone source prefill must reproduce same-candidate source critic scores within 1e-5.',
        step2='Actual native vs split compiled SCOPE-C and matched fusion; identical role prompts/pixels/caps/greedy BF16/thinking off.',
        step3='Report all answer and route changes; independently judge changed answers before claiming retained quality.',
        source_prefill='Same HF generate preparation with cap1, discarded token and source-cache construction fully charged.',
        split='One vLLM generator GPU and one native source-critic GPU; no cross-process KV sharing.',
        timing='Warm per-request end-to-end wall and two-GPU allocated seconds. HTTP durations are not CUDA busy time. No cross-backend busy-GPU/energy claim.',
        deployment='Technical backend port, not a replacement learned policy or a new benchmark quality record.',
        technical_gate_tolerance=1e-5, max_expanded_jobs=20))


def row_for(worker, index=0):
    assert sha(HERE/'INPUTS.jsonl') == json.loads((HERE/'PROTOCOL.json').read_text())['inputs_sha256']
    return read(HERE/'INPUTS.jsonl')[worker+4*index]


def finished_window(family, row):
    """Completed same-host paired executions survive unrelated worker failure.

    Warm string identity is a reported reproducibility diagnostic, not a
    semantic correctness label. Accept all fully executed windows regardless
    of the direction or correctness of their generated-answer changes.
    """
    values=[]
    for phase in ['native','split']:
        path=HERE/phase/family/(sha_text(row['id'])+'.json')
        if not path.exists():return False
        v=json.loads(path.read_text())
        if set(v.get('modes',{}))!={'compiled','fusion'}:return False
        if not (v.get('complete') or v.get('execution_finished')):return False
        values.append(v)
    return values[0]['job']==values[1]['job'] and values[0]['host']==values[1]['host']


def technical(a):
    import numpy as np
    import torch
    from systems.b276_unanchored_cached_choice.run import capture
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    family = FAMILIES[a.task]
    row = row_for(a.worker)
    pair = make_critic(family,a.model)
    with torch.cuda.device(0), pair.adapted.disable_adapter():
        generation, history, native = capture(pair.root,VISUAL_PRIORITY,
            'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'])
        del history
    separate, acquisition = source_prefill(pair.root,row,pair.adapted)
    # Candidate equality isolates prefill/critic behavior, not QA differences.
    scores = {}; checks = {}; errors = {}
    for index, body in enumerate([generation['answer'],'The retrieved sources do not establish an answer.']):
        old = pair.verify(native,row['question'],body,'native_'+str(index))
        new = pair.verify(separate,row['question'],body,'separate_'+str(index))
        errors[str(index)] = dict(probability_linf=float(np.max(np.abs(np.array(old['quality_probabilities'])-new['quality_probabilities']))),
            ranking_absolute=abs(old['ranking_score']-new['ranking_score']),
            hidden_linf=float(np.max(np.abs(np.array(old.pop('hidden'))-new.pop('hidden')))))
        checks[str(index)] = errors[str(index)]['probability_linf']<1e-5 and errors[str(index)]['ranking_absolute']<1e-5
        scores[str(index)] = dict(native=old,separate=new)
    path = HERE/'technical'/family/(str(a.worker)+'.json')
    atomic(path,dict(id=row['id'],family=family,complete=True,passed=all(checks.values()),checks=checks,
        numerical_errors=errors,scores=scores,prefill=acquisition,generated_answer=generation['answer'],
        source_lengths=[native['cache'].get_seq_length(),separate['cache'].get_seq_length()],
        host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID')))
    pair.pool.shutdown()
    assert all(checks.values()),errors
    print(json.dumps(dict(technical_pass=True,family=family,worker=a.worker)),flush=True)


class Split:
    """Mixin preserves the exact inherited SCOPE/C procedures and parsers."""
    def call(self,device,stage,system,user,pages=None,cap=512):
        import urllib.request
        from systems.b17_qwen3vl_quote_ablation.core import image_data_url
        content=[]
        for p in pages or []:
            content.extend([dict(type='text',text=p['id']+':'),dict(type='image_url',image_url=dict(url=image_data_url(Path(p['path']),1003520)))])
        content.append(dict(type='text',text=user))
        payload=dict(model='scope-generator',messages=[dict(role='system',content=system),dict(role='user',content=content)],
            temperature=0,max_tokens=cap,seed=0,chat_template_kwargs=dict(enable_thinking=False),
            # Native decoding exposes all ordinary decoded text, with thinking disabled.
            skip_special_tokens=True,cache_salt=self.cache_salt)
        tick=time.perf_counter()
        request=urllib.request.Request(self.endpoint+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=300) as response:v=json.load(response)
        elapsed=time.perf_counter()-tick
        return dict(stage=stage,answer=(v['choices'][0]['message'].get('content') or '').strip(),
            input_tokens=v['usage']['prompt_tokens'],output_tokens=v['usage']['completion_tokens'],max_tokens=cap,
            finish_reason=v['choices'][0]['finish_reason'],wall_seconds=elapsed,generation_service_wall_seconds=elapsed,
            generation_gpu_seconds=0.,gpu_busy_time_unavailable=True,thinking=False,backend='vllm')

    def joint(self,row,snapshot):
        from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
        from systems.b139_shared_prefix_controller.run import context
        cache = self.cache_pool.submit(source_prefill,self.root,row,self.adapted) if snapshot else None
        result=self.call(0,'joint',VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'])
        if cache is None:return result,None
        state,cost=cache.result()
        # Inherited trace aggregation expects one joint stage. Charge the extra
        # source-prefill CUDA interval separately and disclose it, never as vLLM busy time.
        result['critic_source_prefill']=cost
        result['generation_gpu_seconds']=cost['gpu_seconds']
        return result,state


def clean(result):
    for t in result['trace']:t.pop('hidden',None)
    result['gpu_seconds_partial_only']=True
    result['allocated_two_gpu_seconds']=2*result['wall_seconds']
    return result


def collect(a):
    from systems.b328_compiled_source_policy.serve import Pair
    family=FAMILIES[a.task]
    if all(finished_window(family,row_for(a.worker,i)) for i in range(a.cases_per_worker)):
        print(json.dumps(dict(unchanged_closed_paired_window_reused=True,family=family,worker=a.worker)),flush=True)
        return
    gate=[json.loads(p.read_text()) for p in (HERE/'technical'/family).glob('*.json')]
    assert len(gate)==4 and all(v['passed'] for v in gate),'Technical gate has not passed.'
    if a.phase=='native':pair=Pair(family,a.model)
    else:
        pair=make_critic(family,a.model)
        cls=type('SplitPair',(Split,Pair),{})
        pair.__class__=cls;pair.endpoint=a.endpoint
        pair.cache_pool=ThreadPoolExecutor(max_workers=1)
    for index in range(a.cases_per_worker):
        row=row_for(a.worker,index);path=HERE/a.phase/family/(sha_text(row['id'])+'.json')
        if path.exists():
            previous=json.loads(path.read_text())
            if previous.get('complete') and previous.get('job')==os.environ.get('SLURM_JOB_ID'):continue
            archive=HERE/'interrupted_windows'/a.phase/family/(path.stem+'_'+str(previous.get('job'))+'.json')
            atomic(archive,previous)
        warm={}
        for name in ['compiled','fusion']:
            pair.cache_salt='329-warm::'+family+'::'+row['id']+'::'+name
            warm[name]=clean(pair.execute_policy(row) if name=='compiled' else pair.fusion(row))
        names=['compiled','fusion'] if (a.worker+index)%2==0 else ['fusion','compiled']
        modes={}
        for name in names:
            # Warmup must not give the measured request its completed-answer KV
            # prefix. Share only within the actual measured method execution.
            pair.cache_salt='329-measured::'+family+'::'+row['id']+'::'+name
            modes[name]=clean(pair.execute_policy(row) if name=='compiled' else pair.fusion(row))
        checks={name+'_warm_answer_parity':modes[name]['answer']==warm[name]['answer'] for name in names}
        atomic(path,dict(id=row['id'],family=family,complete=True,execution_finished=True,repeatability_exact=all(checks.values()),backend=a.phase,order=names,modes=modes,
            warmup={k:dict(answer_sha256=sha_text(v['answer']),answer=v['answer'],wall_seconds=v['wall_seconds'],trace=v['trace']) for k,v in warm.items()},
            checks=checks,host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'),
            no_online_reference_or_teacher=True,partial_cuda_timings_not_comparable=True,
            warmup_and_measured_kv_cache_salts_disjoint=True))
        if a.phase=='native':assert all(checks.values()),checks
        print(json.dumps(dict(backend=a.phase,family=family,case=index,worker=a.worker,complete=True)),flush=True)
    pair.pool.shutdown()
    if hasattr(pair,'cache_pool'):pair.cache_pool.shutdown()


def sha_text(body):return hashlib.sha256(body.encode()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','technical','native','split','done']);p.add_argument('--task',type=int);p.add_argument('--worker',type=int);p.add_argument('--model');p.add_argument('--endpoint');p.add_argument('--cases-per-worker',type=int,default=1);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='technical':technical(a)
    elif a.phase=='done':raise SystemExit(0 if finished_window(FAMILIES[a.task],row_for(a.worker)) else 1)
    else:collect(a)
