"""Original Gemma training recipe/data, with only a visual candidate added."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from systems.b349_updated_refine_suite import common as c

ROOT = c.ROOT
HERE = ROOT / 'experiments/b354_gemma_original_plus_visual'
OLD = ROOT / 'experiments/b309_all_expert_source_critic'
FAMILY = 'gemma4_e4b'
OLD_ARMS = ['joint', 'text', 'refined', 'fusion']
ARMS = OLD_ARMS + ['visual']
INITIAL = ['joint', 'text', 'visual']


def rows(): return c.read(HERE / 'inputs' / (FAMILY + '.jsonl'))


def prepare():
    for n in ['inputs', 'data', 'visual', 'source_teacher', 'teacher/primary', 'training/gemma4_e4b',
              'features/gemma4_e4b', 'frozen', 'benchmark', 'smoke', 'locks', 'warm', 'technical', 'runtime']:
        (HERE/n).mkdir(parents=True,exist_ok=True)
    original = c.read(OLD/'inputs/gemma4_e4b.jsonl')
    assert len(original)==432
    if (HERE/'TRAINING_PROTOCOL.json').exists(): return
    # Exact original CAL identities and outcomes, not the later B324 regenerated actors.
    from systems.b304_bounded_portfolio.data import observations
    previous = observations(FAMILY)
    oldcal = {r['id']: dict(quality={a:r['quality'][j].tolist() for j,a in enumerate(OLD_ARMS)},
        work=r['work'], subset=r['subset']) for r in previous}
    calids = [r['id'] for r in previous if r['subset']!='check']
    assert len(calids)==134
    hydrated=[]
    for row in original:
        meta=json.loads((OLD/'features'/FAMILY/c.stem(row)).read_text())
        answers={a:meta['unique_answers'][meta['arm_indices'][a]] for a in OLD_ARMS}
        assert all(answers[a]==body for a,body in row['answers'].items())
        hydrated.append(dict(row,answers=answers))
    (HERE/'ORIGINAL_INPUTS.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in hydrated))
    (HERE/'inputs/gemma4_e4b.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in hydrated))
    c.atomic(HERE/'ORIGINAL_CALIBRATION.json',dict(ids=calids,observations=oldcal))
    original_fit=c.read(OLD/'data/gemma4_e4b.jsonl');assert len(original_fit)==234
    (HERE/'ORIGINAL_FIT.jsonl').write_bytes((OLD/'data/gemma4_e4b.jsonl').read_bytes())
    smoke=sorted(c.benchmark_rows(),key=lambda r:hashlib.sha256(('354-smoke:'+r['id']).encode()).hexdigest())[:8]
    (HERE/'SMOKE_INPUTS.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in smoke))
    c.atomic(HERE/'TRAINING_PROTOCOL.json',dict(only_change='Add Q+V candidate to original Gemma J/T/R/F training and J/T online initial selection',
        original_fit=str(OLD/'data/gemma4_e4b.jsonl'), original_fit_sha256=c.sha(OLD/'data/gemma4_e4b.jsonl'),
        original_inputs=str(OLD/'inputs/gemma4_e4b.jsonl'),original_inputs_sha256=c.sha(OLD/'inputs/gemma4_e4b.jsonl'),
        preserve_original_questions_images_text_answers_labels=True, fitting_questions=234, calibration_questions=134,
        original_labels_never_reannotated=True, new_labels_only_for_visual=True,
        source_supervision='Retain old valid J/T/R/F supervision; annotate V on the exact original sources; invalid V does not discard the question',
        adapter_recipe='Original B309: seed292,r8,alpha16,dropout0,all language Linear targets,4 epochs,8 ranks,AdamW LoRA5e-5/head1e-3',
        readout_recipe='Original B311/B312: equal-context C1 logistic quality heads and alpha1 antisymmetric Ridge ranker; adapted/frozen chosen by original all-candidate CAL ranking rule',
        threshold_recipe='Original B313: CAL Avg3 >= strongest fixed actor and token proxy <= always planning; maximize Avg3 then lower tokens',
        refinement='Original Search/Locate/Ground/Edit anchored on joint draft',
        tie_order=INITIAL+['refined'], original_training_code_sha256=c.sha(ROOT/'systems/b309_all_expert_source_critic/train.py'),
        benchmark_outcomes_not_used_for_training=True, unix=time.time()))


def generate(args):
    from systems.b138_state_aware_cascade.runner import Reader,DIRECT
    reader=Reader(FAMILY,str(c.model_path(FAMILY)))
    for row in rows()[args.worker::8]:
        path=HERE/'visual'/c.stem(row)
        if path.exists():continue
        value=reader.generate(DIRECT,'Question: '+row['question'],row['candidate_pages'],cap=256)[0]
        c.atomic(path,dict(id=row['id'],answer=value['answer'],generation=value,
            original_row_sha256=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()))


def teacher(args):
    from systems.b296_actual_expert_training.source_audit import request,module,uid
    from systems.b339_complete_model_suite.teacher import primary,primary_key
    m=module(); gold={r['question_id']:r for r in c.read(ROOT/'experiments/b324_clean_global_options/DIAGNOSTIC.jsonl')}
    for fixture in c.read(ROOT/'experiments/b296_actual_expert_training/teacher/SOURCE_PREFLIGHT.jsonl'):
        value=request(m,args.endpoint,fixture);labels={v['id']:v for v in value['teacher'].get('candidates',[])}
        assert all(value['annotation_validity'].get(k) and labels.get(k,{}).get('label_valid') is True and labels[k]['correct'] is expected and labels[k]['factually_correct'] is expected for k,expected in fixture['expected'].items())
    c.atomic(HERE/'source_teacher/PREFLIGHT.json',dict(passed=True,original_fixtures=True))
    fit={r['id'] for r in c.read(HERE/'ORIGINAL_FIT.jsonl')}
    source_map=json.loads((ROOT/'experiments/b296_actual_expert_training/teacher/SOURCE_MAP.json').read_text())
    source_inputs={r['uid']:r for r in c.read(ROOT/'experiments/b296_actual_expert_training/teacher/source_inputs.jsonl')}
    cal=set(json.loads((HERE/'ORIGINAL_CALIBRATION.json').read_text())['ids'])
    def one(row):
        if row['id'] not in fit|cal:return
        body=json.loads((HERE/'visual'/c.stem(row)).read_text())['answer']
        if row['id'] in fit:
            dest=HERE/'source_teacher'/c.stem(row)
            if not dest.exists():
                old_request=source_inputs[source_map[FAMILY+'::'+row['id']]['uid']]
                assert all(old_request[k]==row[k] for k in ['question','candidate_pages','policy_chunks'])
                req=dict(id=row['id'],question=row['question'],reference=old_request['reference'],
                    candidate_pages=row['candidate_pages'],policy_chunks=row['policy_chunks'],candidates=[dict(id='A',text=body)])
                req['uid']=uid(req)
                if not body.strip(): result=dict(labels=[0,0,0],valid=True,empty=True)
                else:
                    result=request(m,args.endpoint,req);byid={r['id']:r for r in result['teacher'].get('candidates',[])}
                    valid=bool(result['annotation_validity'].get('A') and byid.get('A',{}).get('label_valid') is True)
                    result.update(valid=valid,labels=[int(byid['A'][k]) for k in c.KEYS] if valid else None)
                c.atomic(dest,result)
        if row['id'] in cal:
            primary(args.endpoint,row,gold[row['id']]['reference_answer'],body,HERE/'teacher/primary'/(primary_key(row,body)+'.json'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:list(pool.map(one,rows()))


def data():
    old={r['id']:r for r in c.read(HERE/'ORIGINAL_FIT.jsonl')};out=[];fit=[];visual_valid=0
    for row in rows():
        visual=json.loads((HERE/'visual'/c.stem(row)).read_text())['answer']
        row=dict(row,answers=dict(row['answers'],visual=visual));out.append(row)
        if row['id'] not in old:continue
        original=old[row['id']]
        assert all(original[k]==row[k] for k in ['question','candidate_pages','policy_chunks'])
        assert all(original['answers'][a]==row['answers'][a] for a in OLD_ARMS)
        label=json.loads((HERE/'source_teacher'/c.stem(row)).read_text())
        known={original['answers'][a] for a in OLD_ARMS if original['supervision_enabled'][a]}
        valid=bool(label['valid'] and visual not in known);visual_valid+=valid
        result=dict(original,answers=row['answers'],quality=dict(original['quality'],visual=label['labels'] if label['valid'] else [0,0,0]),
            supervision_enabled=dict(original['supervision_enabled'],visual=valid))
        assert all(result['quality'][a]==original['quality'][a] and result['supervision_enabled'][a]==original['supervision_enabled'][a] for a in OLD_ARMS)
        fit.append(result)
    assert len(fit)==234 and all(any(r['supervision_enabled'].values()) for r in fit)
    (HERE/'inputs/gemma4_e4b.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in out))
    (HERE/'data/gemma4_e4b.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in fit))
    c.atomic(HERE/'DATA_AUDIT.json',dict(passed=True,fit=234,original_fit_labels_preserved=True,
        original_fit_questions_pages_chunks_and_four_answers_preserved=True,new_visual_supervision=visual_valid,
        original_fit_sha256=c.sha(HERE/'ORIGINAL_FIT.jsonl'),new_fit_sha256=c.sha(HERE/'data/gemma4_e4b.jsonl')))


def loaded(reader,model,head,family,rank=0,world=8):
    import torch
    from systems.b292_trained_source_critic.core import forward
    from systems.b278_pointwise_source_choice.run import prefix_only
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    folder=HERE/'training'/family
    for row in rows()[rank::world]:
        dest=HERE/'features'/family/c.stem(row)
        if dest.exists():continue
        with model.disable_adapter():
            state=prefix_only(reader,VISUAL_PRIORITY,'Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(row['policy_chunks']),row['candidate_pages'])[1]
        bodies=list(dict.fromkeys(row['answers'][a] for a in ARMS));indices={a:bodies.index(row['answers'][a]) for a in ARMS}
        captured={};handle=head.register_forward_pre_hook(lambda m,x:captured.update(h=x[0].detach().float().cpu().numpy().copy()))
        arrays={}
        try:
            with torch.inference_mode():
                for feature in ['adapted','frozen']:
                    hidden=[]
                    for body in bodies:
                        if feature=='frozen':
                            with model.disable_adapter():forward(reader,head,state,row['question'],body)
                        else:forward(reader,head,state,row['question'],body)
                        hidden.append(captured['h'])
                    arrays[feature]=np.asarray(hidden);assert np.isfinite(arrays[feature]).all()
        finally:handle.remove();del state
        oldmeta=json.loads((OLD/'features'/family/c.stem(row)).read_text())
        oldz=np.load((OLD/'features'/family/c.stem(row)).with_suffix('.npz'))['frozen']
        assert all(np.array_equal(arrays['frozen'][indices[a]],oldz[oldmeta['arm_indices'][a]]) for a in OLD_ARMS),'Original frozen source features changed'
        tmp=dest.with_suffix('.tmp.npz');np.savez(tmp,**arrays);tmp.replace(dest.with_suffix('.npz'))
        c.atomic(dest,dict(id=row['id'],arm_indices=indices,unique_answers=bodies,
            feature_sha256=c.sha(dest.with_suffix('.npz')),original_frozen_features_byte_exact=True,
            adapter_sha256=c.sha(folder/'adapter/adapter_model.safetensors')))


def features(args):
    if all((HERE/'features'/FAMILY/c.stem(r)).exists() for r in rows()[args.worker::8]):return
    import torch
    from peft import PeftModel
    from systems.b138_state_aware_cascade.runner import Reader
    reader=Reader(FAMILY,str(c.model_path(FAMILY)));folder=HERE/'training'/FAMILY
    model=PeftModel.from_pretrained(reader.model,str(folder/'adapter'),is_trainable=False).eval();model.requires_grad_(False)
    head=torch.nn.Linear(int(reader.norm.weight.shape[0]),3,device='cuda',dtype=torch.float32)
    head.load_state_dict(torch.load(folder/'quality_head.pt',map_location='cuda',weights_only=True));head.requires_grad_(False)
    loaded(reader,model,head,FAMILY,args.worker,8)


def postfit():
    import torch
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression,Ridge
    from systems.b339_complete_model_suite.teacher import primary_key
    fit={r['id']:r for r in c.read(HERE/'data/gemma4_e4b.jsonl')}
    calrecord=json.loads((HERE/'ORIGINAL_CALIBRATION.json').read_text());calids=set(calrecord['ids'])
    allrows=rows();cal=[r for r in allrows if r['id'] in calids];assert len(cal)==134
    folder=HERE/'training'/FAMILY;profiles={};representations={}
    for feature in ['adapted','frozen']:
        sx=[];sy=[];sw=[];dx=[];dy=[];dw=[];contexts=0;hcal=[]
        for row in allrows:
            meta=json.loads((HERE/'features'/FAMILY/c.stem(row)).read_text());path=(HERE/'features'/FAMILY/c.stem(row)).with_suffix('.npz')
            assert c.sha(path)==meta['feature_sha256'];z=np.load(path)[feature]
            h=np.asarray([z[meta['arm_indices'][a]] for a in ARMS],dtype=np.float64)
            if row['id'] in calids:hcal.append((row['id'],h))
            if row['id'] not in fit:continue
            r=fit[row['id']];enabled=[j for j,a in enumerate(ARMS) if r['supervision_enabled'][a]]
            for j in enabled:sx.append(h[j]);sy.append(r['quality'][ARMS[j]]);sw.append(1/len(enabled))
            # Match B305/B312: the normalization counts every FIT context,
            # including contexts with just one usable distinct answer.
            pairs=[(j,k) for j in enabled for k in enabled if j!=k];contexts+=1
            for j,k in pairs:dx.append(h[j]-h[k]);dy.append(np.asarray(r['quality'][ARMS[j]])-r['quality'][ARMS[k]]);dw.append(1/len(pairs))
        assert contexts==234
        x=np.asarray(sx);y=np.asarray(sy);center=x.mean(0);scale=float(np.sqrt(np.mean((x-center)**2)))
        sample=np.asarray(sw);sample*=len(sample)/sample.sum();ww=[];bb=[]
        for j in range(3):
            clf=LogisticRegression(C=1,solver='lbfgs',max_iter=2000,tol=1e-8,random_state=297)
            clf.fit((x-center)/scale,y[:,j],sample_weight=sample);assert clf.n_iter_[0]<2000
            w=clf.coef_[0]/scale;ww.append(w);bb.append(float(clf.intercept_[0]-w@center))
        head=dict(weight=torch.tensor(np.asarray(ww),dtype=torch.float64),bias=torch.tensor(bb,dtype=torch.float64))
        torch.save(head,folder/(feature+'_source_head.pt'))
        dx=np.asarray(dx);dy=np.asarray(dy);norm=float(np.sqrt(np.mean(np.sum(dx*dx,1))))
        weights=np.asarray(dw);weights*=contexts/weights.sum()
        reg=Ridge(alpha=1,fit_intercept=False,solver='cholesky');reg.fit(dx/norm,dy,sample_weight=weights)
        rank=dict(weight=torch.tensor(reg.coef_/norm,dtype=torch.float64),bias=torch.zeros(3,dtype=torch.float64))
        torch.save(rank,folder/(feature+'_rank_head.pt'))
        hh=dict(hcal);h=np.array([hh[r['id']] for r in cal]);scores=(h@rank['weight'].numpy().T).mean(2)
        labels=[]
        for r in cal:
            oldlabels=calrecord['observations'][r['id']]['quality']
            body=r['answers']['visual'];value=json.loads((HERE/'teacher/primary'/(primary_key(r,body)+'.json')).read_text())['judge']
            labels.append([oldlabels[a] for a in OLD_ARMS]+[[int(value[k]) for k in c.KEYS]])
        labels=np.asarray(labels)
        for i,r in enumerate(cal):
            for j,a in enumerate(ARMS):
                if not r['answers'][a].strip():scores[i,j]=-np.inf
        chosen=scores.argmax(1);counts=labels[np.arange(134),chosen].sum(0)
        profiles[feature]=counts.tolist();representations[feature]=(h,scores,labels)
    # Exact original B312 rule: all observed candidate ranking CAL quality first.
    feature=max(profiles,key=lambda f:(sum(profiles[f]),profiles[f][0],f))
    h,scores,labels=representations[feature];head=torch.load(folder/(feature+'_source_head.pt'),weights_only=True)
    prob=expit(h@head['weight'].numpy().T+head['bias'].numpy());adequacy=prob.min(2)
    initial=[ARMS.index(a) for a in INITIAL];ri=ARMS.index('refined');p=[];states={}
    for i,r in enumerate(cal):
        avail=[j for j in initial if r['answers'][ARMS[j]].strip()] or [initial[0]]
        p.append(max(avail,key=lambda j:(scores[i,j],-initial.index(j))))
    selected=np.asarray(p);gap=adequacy[np.arange(134),selected]
    thresholds=sorted(set([0.,float(max(gap)+1)]+[float(np.nextafter(x,np.inf)) for x in gap]))
    reference=[];basework=[];revisionwork=[]
    for r in cal:
        w=calrecord['observations'][r['id']]['work'];v=json.loads((HERE/'visual'/c.stem(r)).read_text())['generation']
        reference.append(w['joint']+w['search']+w['refined'])
        basework.append(w['joint']+w['search']+w['text']+int(v['output_tokens']))
        revisionwork.append(w['refined'])
    target=max(labels.sum(0).sum(1));threshold_profiles=[]
    for threshold in thresholds:
        expand=gap<threshold;route=selected.copy()
        for i,r in enumerate(cal):
            if expand[i]:
                options=[j for j in initial+[ri] if r['answers'][ARMS[j]].strip()] or [initial[0]]
                route[i]=max(options,key=lambda j:(scores[i,j],-(initial+[ri]).index(j)))
        counts=labels[np.arange(134),route].sum(0);spent=np.array(basework)+expand*np.array(revisionwork)
        record=dict(threshold=threshold,counts=counts.tolist(),refinements=int(expand.sum()),
            avg3_floor=bool(counts.sum()>=target),token_budget=bool(spent.sum()<=sum(reference)),
            qualifies=bool(counts.sum()>=target and spent.sum()<=sum(reference)),generated_tokens=int(spent.sum()))
        threshold_profiles.append(record)
    eligible=[p for p in threshold_profiles if p['qualifies']]
    chosen=max(eligible,key=lambda p:(sum(p['counts']),-p['generated_tokens'])) if eligible else None
    c.atomic(HERE/'CALIBRATION.json',dict(chosen=chosen,feature=feature,feature_profiles=profiles,profiles=threshold_profiles,
        n=134,original_B312_feature_rule=True,original_B313_threshold_rule=True,original_data_and_labels_preserved=True))
    if chosen is None:
        (HERE/'REPORT.md').write_text('# Original Gemma + visual candidate\n\nThe original training and labeling data were preserved. No refinement threshold satisfied the original B313 calibration quality/token-budget conditions after adding the visual draft. Full evaluation is blocked by the unchanged acceptance rule; no substitute policy was silently selected.\n')
        raise RuntimeError('No threshold meets unchanged original B313 requirements; see CALIBRATION.json')
    config=dict(family=FAMILY,feature=feature,threshold=chosen['threshold'],adapter=str(folder/'adapter'),
        adapter_sha256=c.sha(folder/'adapter/adapter_model.safetensors'),absolute_head=str(folder/(feature+'_source_head.pt')),
        absolute_sha256=c.sha(folder/(feature+'_source_head.pt')),ranking_head=str(folder/(feature+'_rank_head.pt')),
        ranking_sha256=c.sha(folder/(feature+'_rank_head.pt')),training_arms=ARMS,initial=INITIAL)
    c.atomic(HERE/'frozen/gemma4_e4b.json',config)
    c.atomic(HERE/'FROZEN.json',dict(source_sha256=c.sha(HERE/'frozen/gemma4_e4b.json'),calibration_sha256=c.sha(HERE/'CALIBRATION.json'),
        threshold=chosen['threshold'],unix=time.time()))
    c.atomic(HERE/'PROTOCOL.json',dict(source_config_sha256=c.sha(HERE/'frozen/gemma4_e4b.json'),
        original_training_schema_preserved=True,only_add_visual_candidate=True))
    print(json.dumps(dict(feature=feature,chosen=chosen)),flush=True)


def runtime(args):
    import systems.b353_gemma_three_joint_refine.run as execution
    c.config_path=lambda f:HERE/'frozen'/(f+'.json')
    c.policy_path=lambda f:HERE/'unused_policy'/(f+'.json')
    execution.HERE=HERE;execution.INITIAL=INITIAL;execution.ROLES=INITIAL+['refined']
    if args.phase in ['smoke','full']:execution.full(args)
    elif args.phase=='grade':execution.grade(args)
    else:
        execution.report()
        p=HERE/'RESULTS.json';result=json.loads(p.read_text());result.pop('frozen_checker_not_retrained',None)
        result.update(checker_retrained_using_original_schema=True,original_fit_contexts=234,only_add_visual=True)
        c.atomic(p,result)
        text=(HERE/'REPORT.md').read_text()
        start=text.index('Joint, visual and textual drafts');end=text.index('\n\n| Method')
        text=text[:start]+('The original Gemma checker training data, old J/T/R/F answers and labels, source prefixes, '
            'training hyperparameters, readout fitting and calibration rules were preserved. Q+V is the only added '
            'training and initial-answer candidate. The checker was retrained on all 234 original fitting questions. '
            'Refinement remains joint-start. The DATA_AUDIT.json records preservation checks.')+text[end:]
        (HERE/'REPORT.md').write_text(text)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','generate','teacher','data','features','postfit','smoke','full','grade','report'])
    p.add_argument('--worker',type=int,default=0);p.add_argument('--batch',type=int,default=0);p.add_argument('--endpoint',default='')
    a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='generate':generate(a)
    elif a.phase=='teacher':teacher(a)
    elif a.phase=='data':data()
    elif a.phase=='features':features(a)
    elif a.phase=='postfit':postfit()
    else:runtime(a)
