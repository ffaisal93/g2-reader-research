"""Previous five-route policy recipe with frozen B354 three-draft C&R."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from systems.b349_updated_refine_suite import common as c

HERE=c.ROOT/'experiments/b356_gemma_three_adaptive'
CHECKER=c.ROOT/'experiments/b354_gemma_original_plus_visual/frozen/gemma4_e4b.json'
DEV=c.ROOT/'experiments/b324_clean_global_options'
FAMILY='gemma4_e4b'
INITIAL=['joint','text','visual']
ARMS=INITIAL+['refined']
ACTIONS=['keep','visual_expert','fusion','dr_v','dr_vt']


def rows():return c.read(DEV/'INPUTS.jsonl')
def actor(row):return json.loads((DEV/'records'/FAMILY/c.stem(row)).read_text())


def choose(arms,answers,ranks):
    available=[a for a in arms if answers[a].strip()] or [arms[0]]
    return max(available,key=lambda a:(ranks[a],-arms.index(a)))


def features(row,answers,p,rank,h,threshold):
    from systems.b324_clean_global_options.postfit import provenance
    initial=choose(INITIAL,answers,rank)
    expanded=bool(min(p[initial])<threshold)
    selected=choose(INITIAL+(['refined'] if expanded else []),answers,rank)
    hidden=np.asarray(h[selected]);projection=np.random.default_rng(324).standard_normal((hidden.size,16))/np.sqrt(hidden.size)
    # Keep the original41 fields. Visual selection is the implicit fourth
    # category (all three original J/T/R indicators zero), not missing data.
    x=np.r_[hidden@projection,p[selected],rank[selected],
        [float(selected==a) for a in ['joint','text','refined']],float(expanded),
        p['joint'],p['text'],np.log1p([len(answers[a]) for a in ['joint','text',selected]]),
        float(answers['joint']==answers['text']),
        float(expanded and answers['refined']==answers['joint']),
        float(expanded and answers['refined']==answers['text']),
        float(expanded and not answers['refined'].strip()),provenance(row)]
    assert x.shape==(41,) and np.isfinite(x).all()
    return initial,selected,expanded,x


def prepare():
    for name in ['features','frozen','smoke','benchmark','timing','locks','teacher/primary','technical','warm','runtime']:
        (HERE/name).mkdir(parents=True,exist_ok=True)
    (HERE/'INPUTS.jsonl').write_bytes((c.HERE/'INPUTS.jsonl').read_bytes())
    (HERE/'TIMING_INPUTS.jsonl').write_bytes((c.HERE/'TIMING_INPUTS.jsonl').read_bytes())
    (HERE/'SMOKE_INPUTS.jsonl').write_bytes((c.ROOT/'experiments/b354_gemma_original_plus_visual/SMOKE_INPUTS.jsonl').read_bytes())
    if not (HERE/'PROTOCOL.json').exists():
        c.atomic(HERE/'PROTOCOL.json',dict(actions=ACTIONS,checker=str(CHECKER),checker_sha256=c.sha(CHECKER),
            source_checker_and_refinement_threshold_unchanged=True,keep='B354 three-draft Check-and-Refine',
            policy_fitting='Original B327 five-route recipe on the exact B324234 FIT /134 CAL questions and route outcomes',
            features=41,visual_selected_encoding='J/T/R indicator fields all zero; selected hidden state and scores are visual',
            no_previous_adaptive_quality_floor=True,no_benchmark_policy_fitting=True,
            generator_options_unchanged=True,initial_drafts=INITIAL,refinement_anchor='joint',unix=time.time()))


def pair(endpoint):
    c.config_path=lambda f:CHECKER
    c.policy_path=lambda f:HERE/'unused_policy.json'
    import systems.b349_updated_refine_suite.critic as critic
    # This module may already have been imported by the feature worker.
    # Update its captured providers as well as the common-module providers.
    critic.config_path=c.config_path;critic.policy_path=c.policy_path
    assert c.sha(CHECKER)==json.loads((HERE/'PROTOCOL.json').read_text())['checker_sha256']
    reader=critic.make_pair(FAMILY,endpoint)
    assert reader.config==json.loads(CHECKER.read_text()),'Wrong checker configuration loaded'
    return reader


def extract(args):
    from systems.b349_updated_refine_suite.critic import source_state
    reader=pair('http://127.0.0.1:1')
    try:
        for row in rows()[args.worker::8]:
            dest=HERE/'features'/c.stem(row)
            if dest.exists():continue
            a=actor(row);bodies=list(dict.fromkeys(a['answers'][arm] for arm in ARMS));indices={arm:bodies.index(a['answers'][arm]) for arm in ARMS}
            state=source_state(reader.root,reader.adapted,row,FAMILY);values=[]
            for body in bodies:
                value=reader.verify(state,row['question'],body,'three_draft_policy_fit')
                values.append(value.pop('hidden'))
            del state
            temp=dest.with_suffix('.tmp.npz');np.savez(temp,hidden=np.asarray(values));temp.replace(dest.with_suffix('.npz'))
            c.atomic(dest,dict(id=row['id'],arm_indices=indices,unique_answers=bodies,
                checker_sha256=c.sha(CHECKER),feature_sha256=c.sha(dest.with_suffix('.npz'))))
    finally:reader.pool.shutdown();reader.cache_pool.shutdown()


def fit():
    import torch
    from scipy.special import expit
    from systems.b327_full_information_policy.run import tree_fit,tree_predict,PRICES
    from systems.b349_updated_refine_suite.route_policy import work_profile
    config=json.loads(CHECKER.read_text());quality_head=torch.load(config['absolute_head'],map_location='cpu',weights_only=True)
    ranking=torch.load(config['ranking_head'],map_location='cpu',weights_only=True)
    rr=rows();fitmask=np.array([r['split']=='fit' for r in rr]);cal=~fitmask;assert (fitmask.sum(),cal.sum())==(234,134)
    mapping=json.loads((DEV/'teacher/PRIMARY_MAP.json').read_text());actors=[];observations=[]
    for row in rr:
        a=actor(row);actors.append(a);meta=json.loads((HERE/'features'/c.stem(row)).read_text())
        path=(HERE/'features'/c.stem(row)).with_suffix('.npz');assert meta['feature_sha256']==c.sha(path)
        assert meta['checker_sha256']==c.sha(CHECKER)
        z=np.load(path)['hidden'];h={arm:np.asarray(z[meta['arm_indices'][arm]],dtype=np.float64) for arm in ARMS}
        assert all(meta['unique_answers'][meta['arm_indices'][arm]]==a['answers'][arm] for arm in ARMS)
        p={arm:expit(h[arm]@quality_head['weight'].numpy().T+quality_head['bias'].numpy()) for arm in ARMS}
        rank={arm:float(np.mean(h[arm]@ranking['weight'].numpy().T+ranking['bias'].numpy())) for arm in ARMS}
        initial,selected,expanded,x=features(row,a['answers'],p,rank,h,config['threshold'])
        labels={}
        for arm in a['answers']:
            uid=mapping[FAMILY+'::'+arm+'::'+row['id']]
            v=json.loads((DEV/'teacher/primary'/(uid+'.json')).read_text())['judge']
            assert all(type(v[k]) is bool for k in c.KEYS);labels[arm]=[int(v[k]) for k in c.KEYS]
        base=labels[selected];options=['visual_expert','fusion','dr_visual','dr_visual_text']
        valid=[True]+[bool(a['answers'][arm].strip()) for arm in options]
        outcomes=[base]+[labels[arm] if valid[j+1] else base for j,arm in enumerate(options)]
        observations.append(dict(id=row['id'],group=row['source_group_id'],split=row['split'],
            selected=selected,expanded=expanded,x=x.tolist(),base=base,outcomes=outcomes,valid=valid,labels=labels))
    work=work_profile(actors,fitmask);plan=sum(work[k] for k in ['search','locate','ground'])
    fusion=sum(work[k] for k in ['fusion_visual','fusion_text','fusion'])
    root=np.array([work['joint']+work['text']+work['direct']+(plan+work['refined'] if o['expanded'] else 0.) for o in observations])
    # The direct visual call is already available in the new keep route.
    extra=np.array([[0.,work['fusion_visual'],fusion,
        work['dr_visual']+(0. if o['expanded'] else plan),
        work['text_ground']+work['dr_visual_text']+(0. if o['expanded'] else plan)] for o in observations])
    unit=float(extra[fitmask,1:].mean());x=np.array([o['x'] for o in observations]);base=np.array([o['base'] for o in observations])
    outcomes=np.array([o['outcomes'] for o in observations]);gains=(outcomes-base[:,None,:]).mean(2)
    fold=np.array([int(hashlib.sha256(('327-policy-fold::'+o['group']).encode()).hexdigest(),16)%5 for o in observations])
    fixed={arm:np.sum([o['labels'][arm] for o,use in zip(observations,cal) if use],axis=0).tolist() for arm in actors[0]['answers']}
    strict=max(v[0] for v in fixed.values());avg=max(sum(v) for v in fixed.values());trees=[];profiles=[]
    for price in PRICES:
        cv=[]
        if np.isfinite(price):
            utility=gains-price*extra/unit
            for depth in range(4):
                selected=np.full(len(rr),-1,dtype=int)
                for k in range(5):
                    train=fitmask&(fold!=k);held=fitmask&(fold==k)
                    assert not {o['group'] for o,use in zip(observations,train) if use}&{o['group'] for o,use in zip(observations,held) if use}
                    t=tree_fit(x[train],utility[train],depth);selected[held]=tree_predict(t,x[held])
                cv.append(float(utility[np.where(fitmask)[0],selected[fitmask]].mean()))
            depth=max(range(4),key=lambda d:(cv[d],-d));tree=tree_fit(x[fitmask],utility[fitmask],depth)
        else:depth=0;tree=dict(action=0,count=234)
        actions=tree_predict(tree,x);counts=outcomes[np.arange(len(rr)),actions][cal].sum(0)
        # Preserve original conservative calibration costing: root + extra.
        costs=root+extra[np.arange(len(rr)),actions]
        checks=dict(preserve_keep_each_metric=bool(np.all(counts>=base[cal].sum(0))),
            match_best_fixed_strict=bool(counts[0]>=strict),exceed_best_fixed_avg3=bool(counts.sum()>avg),
            generation_proxy_below_fusion=bool(costs[cal].sum()<fusion*cal.sum()))
        trees.append(tree);profiles.append(dict(price=float(price) if np.isfinite(price) else None,depth=depth,
            counts=counts.tolist(),checks=checks,eligible=all(checks.values()),cv=cv,
            generation_work_proxy=float(costs[cal].sum()),actions=np.bincount(actions[cal],minlength=5).tolist()))
    eligible=[i for i,p in enumerate(profiles) if p['eligible']]
    selected=max(eligible,key=lambda i:(sum(profiles[i]['counts']),-profiles[i]['generation_work_proxy'])) if eligible else None
    tree=trees[selected] if selected is not None else dict(action=0,count=234)
    c.atomic(HERE/'frozen/POLICY.json',dict(tree=tree,actions=ACTIONS,selected_index=selected,
        profiles=profiles,candidate_trees=trees,fixed_cal_counts=fixed,keep_cal_counts=base[cal].sum(0).tolist(),
        fit=234,cal=134,features=41,source_config_sha256=c.sha(CHECKER),no_previous_adaptive_quality_floor=True))
    c.atomic(HERE/'OBSERVATIONS.json',observations)
    c.atomic(HERE/'FROZEN.json',dict(policy_sha256=c.sha(HERE/'frozen/POLICY.json'),source_sha256=c.sha(CHECKER),
        frozen_before_benchmark=True,unix=time.time()))
    print(json.dumps(dict(selected_index=selected,tree=tree)),flush=True)


def main(args):
    if args.phase=='prepare':prepare()
    elif args.phase=='features':extract(args)
    elif args.phase=='fit':fit()
    else:
        from systems.b356_gemma_three_adaptive.runtime import main as execute
        execute(args)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','features','fit','smoke','full','grade','report'])
    p.add_argument('--worker',type=int,default=0);p.add_argument('--batch',type=int,default=0);p.add_argument('--endpoint',default='')
    main(p.parse_args())
