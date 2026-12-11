"""Blinded held-out grading and paired measurement; never tunes the policy."""
import argparse,concurrent.futures,hashlib,importlib.util,json,os,time
from pathlib import Path
import numpy as np
from systems.b194_joint_reuse_value.collect import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key
from systems.b190_budget512_confirmation.paired_grade import SYSTEM
KEYS=['correct','factually_correct','complete']
MODES=['always_full','always_joint','adaptive']
ASSESS=HERE/'q3_confirmation_assessment'

def prepare():
    gold={r['question_id']:r for r in read(SOURCE/'splits/confirmation/diagnostic.jsonl')};requests={};mapping={};pairs={}
    for family in ['q3']:
        paths=sorted((HERE/'confirmation_serving'/family).glob('*.json'));assert len(paths)==200
        for path in paths:
            r=json.loads(path.read_text());assert all(r['checks'].values());g=gold[r['id']]
            for mode in MODES:
                answer=r['modes'][mode]['answer'];uid=key(r['id'],answer)
                requests[uid]=dict(uid=uid,id=r['id'],question=g['question'],reference=g['reference_answer'],draft=answer)
                mapping[family+'::'+mode+'::'+r['id']]=uid
            a=r['modes']['always_joint']['answer'].strip();b=r['modes']['always_full']['answer'].strip()
            if a==b:continue
            for reverse in [False,True]:
                payload=dict(id=r['id'],question=g['question'],reference=g['reference_answer'],A=b if reverse else a,B=a if reverse else b)
                uid=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
                pairs[family+'::'+r['id']+'::'+str(reverse)]=dict(payload,uid=uid,reverse=reverse)
    banks=[ROOT/'experiments'/e/'confirmation_assessment/teacher/primary' for e in ['b178_solver_prefill_value','b190_budget512_confirmation','b191_joint_first_value']]
    reused=0
    for uid in requests:
        dest=ASSESS/'teacher/primary'/(uid+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        for bank in banks:
            src=bank/(uid+'.json')
            if src.exists():
                if not dest.exists():os.link(src,dest)
                reused+=1;break
    write(ASSESS/'teacher/primary_inputs.jsonl',sorted(requests.values(),key=lambda r:r['uid']));write(ASSESS/'teacher/support_inputs.jsonl',[])
    atomic(ASSESS/'teacher/MAP.json',mapping);atomic(ASSESS/'teacher/PREPARATION.json',dict(unique_candidates=len(requests),exact_answer_annotations_reused=reused,no_weight_or_threshold_updates=True,method_and_model_blind=True))
    atomic(ASSESS/'PAIRED_INPUTS.json',pairs)

def judge(a):
    import systems.b164_cheap_first_native.grade as shared
    shared.HERE=ASSESS;shared.judge(a)
    spec=importlib.util.spec_from_file_location('basejudge',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    unique={r['uid']:r for r in json.loads((ASSESS/'PAIRED_INPUTS.json').read_text()).values()}
    def call(r):
        dest=ASSESS/'paired_grades'/(r['uid']+'.json')
        if dest.exists():return
        claim=ASSESS/'paired_claims'/r['uid'];claim.parent.mkdir(parents=True,exist_ok=True)
        try:claim.mkdir()
        except FileExistsError:return
        user='Question: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate A:\n'+r['A']+'\nCandidate B:\n'+r['B']
        payload=mod.post('http://127.0.0.1:8000/v1/chat/completions',dict(model='Qwen3.5-27B',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user)],temperature=0,max_tokens=192,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')))
        choice=payload['choices'][0];raw=choice['message']['content'];v=json.loads(raw)
        assert choice['finish_reason']=='stop' and all(isinstance(v[x][k],bool) for x in ['A','B'] for k in KEYS),(r['uid'],raw)
        atomic(dest,dict(judge=v,raw=raw,usage=payload.get('usage'),prompt_sha256=hashlib.sha256((SYSTEM+user).encode()).hexdigest()))
        claim.rmdir()
    # Work stealing lets an already-warm teacher finish when the other array
    # task is still queued. Atomic per-request claims prevent duplicate calls.
    todo=sorted(unique.values(),key=lambda r:r['uid'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:list(pool.map(call,todo))

def comparison(scores,costs,lats,method,base,boot):
    delta=scores[method]-scores[base];gpu=costs[method];bgpu=costs[base];lat=lats[method];blat=lats[base]
    return dict(delta_pp=dict(zip(KEYS,(100*delta.mean(0)).tolist())),delta_source_cluster95_pp={k:np.percentile([100*delta[ix,j].mean() for ix in boot],[2.5,97.5]).tolist() for j,k in enumerate(KEYS)},
        gains=(delta>0).sum(0).tolist(),harms=(delta<0).sum(0).tolist(),gpu_saving_percent=float(100*(1-gpu.sum()/bgpu.sum())),
        gpu_saving_source_cluster95=np.percentile([100*(1-gpu[ix].sum()/bgpu[ix].sum()) for ix in boot],[2.5,97.5]).tolist(),
        latency_saving_percent=float(100*(1-lat.sum()/blat.sum())),latency_saving_source_cluster95=np.percentile([100*(1-lat[ix].sum()/blat[ix].sum()) for ix in boot],[2.5,97.5]).tolist())

def report():
    mapping=json.loads((ASSESS/'teacher/MAP.json').read_text());pairs=json.loads((ASSESS/'PAIRED_INPUTS.json').read_text());frozen=json.loads((HERE/'frozen/FINAL_FREEZE.json').read_text());out={}
    for family in ['q3']:
        rows=[json.loads(p.read_text()) for p in sorted((HERE/'confirmation_serving'/family).glob('*.json'))];assert len(rows)==200 and len({r['id'] for r in rows})==200
        assert all(all(r['checks'].values()) and r['head_sha256']==frozen['head_sha256'][family] for r in rows)
        assert sum(r['order'].index('always_full')<r['order'].index('adaptive') for r in rows)==100
        scores={};costs={};lats={};methods={}
        for mode in MODES:
            scores[mode]=np.array([[int(json.loads((ASSESS/'teacher/primary'/(mapping[family+'::'+mode+'::'+r['id']]+'.json')).read_text())['judge'][k]) for k in KEYS] for r in rows])
            costs[mode]=np.array([r['modes'][mode]['gpu_seconds'] for r in rows]);lats[mode]=np.array([r['modes'][mode]['response_seconds'] for r in rows])
            methods[mode]=dict(primary_percent=dict(zip(KEYS,(100*scores[mode].mean(0)).tolist())),mean_gpu_seconds=float(costs[mode].mean()),mean_response_seconds=float(lats[mode].mean()),mean_calls=float(np.mean([len(r['modes'][mode]['trace']) for r in rows])))
        groups=sorted({r['source_group_id'] for r in rows});indices={g:[i for i,r in enumerate(rows) if r['source_group_id']==g] for g in groups};rng=np.random.default_rng(191200)
        boot=[np.concatenate([indices[groups[i]] for i in rng.integers(len(groups),size=len(groups))]) for _ in range(4000)]
        comparisons={m+'_vs_'+b:comparison(scores,costs,lats,m,b,boot) for m,b in [('adaptive','always_full'),('adaptive','always_joint'),('always_joint','always_full')]}
        # Independent hardware-cluster timing sensitivity.
        hosts=sorted({r['modes']['always_full']['measurement_provenance']['host'] for r in rows});hi={h:[i for i,r in enumerate(rows) if r['modes']['always_full']['measurement_provenance']['host']==h] for h in hosts}
        hb=[np.concatenate([hi[hosts[i]] for i in rng.integers(len(hosts),size=len(hosts))]) for _ in range(4000)]
        hardware={}
        for m,b in [('adaptive','always_full'),('adaptive','always_joint'),('always_joint','always_full')]:
            hardware[m+'_vs_'+b]={field:np.percentile([100*(1-data[m][ix].sum()/data[b][ix].sum()) for ix in hb],[2.5,97.5]).tolist() for field,data in [('gpu',costs),('latency',lats)]}
        paired={}
        for method,base in [('adaptive','always_full'),('adaptive','always_joint'),('always_joint','always_full')]:
            order={}
            for reverse in [False,True]:
                ds=[]
                for r in rows:
                    aid=r['modes'][method]['answer'].strip();bid=r['modes'][base]['answer'].strip()
                    if aid==bid:ds.append(np.zeros(3));continue
                    req=pairs[family+'::'+r['id']+'::'+str(reverse)];g=json.loads((ASSESS/'paired_grades'/(req['uid']+'.json')).read_text())['judge'];d=np.array([int(g['A'][k])-int(g['B'][k]) for k in KEYS]);d=-d if reverse else d
                    j=r['modes']['always_joint']['answer'].strip();f=r['modes']['always_full']['answer'].strip();assert {aid,bid}=={j,f}
                    ds.append(d if aid==j else -d)
                order[str(reverse)]=dict(zip(KEYS,(100*np.mean(ds,0)).tolist()))
            paired[method+'_vs_'+base]=dict(delta_pp_by_order=order,both_orders_point_nondegradation_1pp=all(v>=-1 for o in order.values() for v in o.values()))
        c=comparisons['adaptive_vs_always_full'];j=comparisons['always_joint_vs_always_full']
        def passes(v,pair):return bool(all(x>=-1 for x in v['delta_pp'].values()) and v['gpu_saving_percent']>=5 and v['gpu_saving_source_cluster95'][0]>0 and v['latency_saving_source_cluster95'][0]>0 and pair['both_orders_point_nondegradation_1pp'])
        dominated=bool(all((scores['always_joint'].mean(0)-scores['adaptive'].mean(0))>=0) and costs['always_joint'].sum()<=costs['adaptive'].sum() and lats['always_joint'].sum()<=lats['adaptive'].sum())
        out[family]=dict(questions=200,source_groups=len(groups),hardware_hosts=len(hosts),continued=sum(r['continued'] for r in rows),all_parity_pass=True,methods=methods,comparisons=comparisons,hardware_cluster95=hardware,blinded_paired=paired,
            adaptive_empirical_cost_quality_criterion_vs_full=passes(c,paired['adaptive_vs_always_full']),joint_empirical_cost_quality_criterion_vs_full=passes(j,paired['always_joint_vs_always_full']),
            adaptive_dominated_by_always_joint=dominated,quality_population_1pp_nondegradation_ci_pass=all(v[0]>=-1 for v in c['delta_source_cluster95_pp'].values()))
    atomic(HERE/'Q3_INDEPENDENT_CONFIRMATION_REPORT.json',dict(families=out,policy_frozen_before_confirmation=True,confirmation_quality_used_for_tuning=False,online_teacher=False,scope='Native source-disjoint study with five provided visual pages and split-local corpus retrieval. Warmed active GPU-generation intervals and response latency with two resident replicas, not billed allocation, energy, continuous-batch throughput or the full original VisDoM benchmark.',caveat='Visual retrieval uses target paper plus nine hash distractor papers; textual BM25 uses all papers in the split. FIT includes synthetic SPIQA, confirmation is human. Point quality criteria do not establish population noninferiority.'))

def workflow():
    while not all(len(list((HERE/'confirmation_serving'/f).glob('*.json')))==200 for f in ['q3']):time.sleep(25)
    prepare()
    from systems.b159_native_refinement_value.workflow import queue,submit
    from systems.b158_native_continuation_value.workflow import run
    requests=read(ASSESS/'teacher/primary_inputs.jsonl');paired=json.loads((ASSESS/'PAIRED_INPUTS.json').read_text());unique={r['uid'] for r in paired.values()}
    template=(ROOT/'experiments/b181_answer_evidence_boundary/frontier/grade.sbatch').read_text().replace('b181_answer_evidence_boundary','b194_joint_reuse_value/q3_confirmation_assessment').replace('answer-evidence-fit-grades','joint-first-confirmation-grades').replace('systems.b194_joint_reuse_value/q3_confirmation_assessment.grade judge','systems.b194_joint_reuse_value.q3_assessment judge').replace('--num-shards 1','--num-shards 2')
    (ASSESS/'frontier').mkdir(parents=True,exist_ok=True);(ASSESS/'logs').mkdir(exist_ok=True);(ASSESS/'frontier/grade.sbatch').write_text(template)
    statepath=ASSESS/'JOBS.json';state=json.loads(statepath.read_text()) if statepath.exists() else dict(jobs=[])
    while True:
        if all((ASSESS/'teacher/primary'/(r['uid']+'.json')).exists() for r in requests) and all((ASSESS/'paired_grades'/(u+'.json')).exists() for u in unique):report();return
        q=queue();active=any(any(v[0]==j or v[0].startswith(j+'_') for j in state['jobs']) for v in q)
        if not active:
            for j in state['jobs']:
                status=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2']);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),status
            # A timed-out process cannot execute its Python finally block.
            # No grading job remains active here; release only work leases,
            # retaining every completed annotation and original prompt.
            import shutil
            claims=ASSESS/'teacher/claims'
            if claims.exists():shutil.rmtree(claims)
            paired_claims=ASSESS/'paired_claims'
            if paired_claims.exists():shutil.rmtree(paired_claims)
            if all((ASSESS/'teacher/primary'/(r['uid']+'.json')).exists() for r in requests):
                ordered=sorted(unique)
                wanted=[s for s in range(2) if any(not (ASSESS/'paired_grades'/(u+'.json')).exists() for u in ordered[s::2])]
            else:wanted=[0,1]
            tasks=wanted[:max(0,20-len(q))]
            if tasks:
                j=submit(str(ASSESS/'frontier/grade.sbatch'),tasks)
                if j:state['jobs'].append(j);atomic(statepath,state)
        time.sleep(25)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report','workflow']);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
    if a.phase=='judge':judge(a)
    else:globals()[a.phase]()
