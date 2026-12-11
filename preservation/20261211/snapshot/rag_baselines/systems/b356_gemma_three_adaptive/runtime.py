"""Lazy five-route execution around the frozen three-draft source checker."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
import random
import statistics
import time
import numpy as np
from systems.b356_gemma_three_adaptive.run import *
from systems.b349_updated_refine_suite.execution import Executor


class AdaptiveExecutor(Executor):
    def joint(self):
        from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
        from systems.b139_shared_prefix_controller.run import context
        return self.call('joint',VISUAL_PRIORITY,'Question: '+self.row['question']+'\n\nRetrieved supporting text chunks:\n'+context(self.row['policy_chunks']),self.row['candidate_pages'],512)

    def check(self):
        if self.check_result is not None:return self.check_result
        from systems.b349_updated_refine_suite.critic import source_state
        from systems.b139_shared_prefix_controller.run import BASE_SYSTEM,answer as parse
        tick=time.perf_counter();r=self.row
        source=self.pair.cache_pool.submit(source_state,self.pair.root,self.pair.adapted,r,FAMILY)
        jf=self.pool.submit(self.joint);tf=self.pool.submit(self.text);vf=self.pool.submit(self.visual)
        answers=dict(joint=jf.result()['answer'],text=tf.result()['answer'],visual=vf.result()['answer'])
        state=source.result();scores={};hidden={}
        def score(body):
            if body not in scores:
                value=self.pair.verify(state,r['question'],body,'three_draft_source_check')
                hidden[body]=value.pop('hidden');scores[body]=value
            return scores[body]
        for body in answers.values():score(body)
        ranks={a:score(b)['ranking_score'] for a,b in answers.items()}
        initial=choose(INITIAL,answers,ranks)
        expanded=min(score(answers[initial])['quality_probabilities'])<self.pair.config['threshold']
        if expanded:
            search=self.search();note=self.visual_note(search)
            raw=self.call('joint_refined',BASE_SYSTEM,'Original question:\n'+r['question']+
                '\n\nDirect answer draft from images and supporting text:\n'+answers['joint']+
                '\n\nGrounded visual evidence note:\n'+note['answer'])
            answers['refined']=parse(raw['answer']) or answers['joint'];score(answers['refined'])
        p={a:score(b)['quality_probabilities'] for a,b in answers.items()}
        rank={a:score(b)['ranking_score'] for a,b in answers.items()}
        h={a:hidden[b] for a,b in answers.items()}
        first,selected,flag,x=features(r,answers,p,rank,h,self.pair.config['threshold'])
        assert first==initial and flag==expanded
        del state
        self.check_result=dict(answer=answers[selected],drafts=answers,initial_selected=initial,selected=selected,
            refinement_executed=bool(expanded),features=x.tolist(),scores=scores,trace=list(self.trace),
            wall_seconds=time.perf_counter()-tick,source_sha256=c.sha(CHECKER),refinement_anchor='joint')
        return self.check_result

    def route(self,action):
        if action==0:return self.check()['answer']
        if action==1:
            from systems.b104_visdom_reader.run_visdom import reader_prompt,GENERIC_QA_PROMPT,extract_sections
            v=self.call('fusion_visual','',reader_prompt(self.row['question'],GENERIC_QA_PROMPT,'visual'),self.row['candidate_pages'],512)
            return extract_sections(v['answer'])['Answer'].strip()
        if action==2:return self.fusion()
        if action in [3,4]:return self.refine(action==4)
        raise ValueError(action)

    def adaptive(self,policy):
        from systems.b328_compiled_source_policy.policy import resolve,known_from_retrieval
        tick=time.perf_counter();tree=policy['tree'];known=known_from_retrieval(tree,self.row)
        action=resolve(tree,known)
        if action is None:
            known.update(enumerate(self.check()['features']));action=resolve(tree,known)
        assert action in range(5)
        body=self.route(action);fallback=not body.strip()
        if fallback:body=self.check()['answer']
        return dict(answer=body,action=action,action_name=ACTIONS[action],trace=list(self.trace),
            check_refine_executed=self.check_result is not None,empty_fallback=fallback,
            wall_seconds=time.perf_counter()-tick,policy_sha256=c.sha(HERE/'frozen/POLICY.json'),
            source_sha256=c.sha(CHECKER),actual_conditional_execution=True,no_online_teacher=True)


def validate(reader):
    import torch
    from scipy.special import expit
    from systems.b349_updated_refine_suite.critic import source_state
    row=rows()[0];a=actor(row);meta=json.loads((HERE/'features'/c.stem(row)).read_text())
    z=np.load((HERE/'features'/c.stem(row)).with_suffix('.npz'))['hidden']
    q=torch.load(reader.config['absolute_head'],map_location='cpu',weights_only=True)
    rank=torch.load(reader.config['ranking_head'],map_location='cpu',weights_only=True)
    state=source_state(reader.root,reader.adapted,row,FAMILY);ps={};rs={};hs={};errors={}
    for arm in ARMS:
        h=np.asarray(z[meta['arm_indices'][arm]],dtype=np.float64)
        v=reader.verify(state,row['question'],a['answers'][arm],'policy_technical_parity')
        ps[arm]=v['quality_probabilities'];rs[arm]=v['ranking_score'];hs[arm]=v['hidden']
        errors[arm]=max(float(np.max(np.abs(expit(h@q['weight'].numpy().T+q['bias'].numpy())-ps[arm]))),
            abs(float(np.mean(h@rank['weight'].numpy().T+rank['bias'].numpy()))-rs[arm]))
    del state
    assert max(errors.values())<1e-4,errors
    initial,selected,expanded,x=features(row,a['answers'],ps,rs,hs,reader.config['threshold'])
    observation=json.loads((HERE/'OBSERVATIONS.json').read_text())[0]
    assert np.max(np.abs(x-observation['x']))<1e-4
    assert selected==observation['selected'] and expanded==observation['expanded']
    c.atomic(HERE/'technical/PARITY.json',dict(passed=True,errors=errors,feature_linf=float(np.max(np.abs(x-observation['x'])))))


def collect(args):
    smoke=args.phase=='smoke';allrows=c.read(HERE/('SMOKE_INPUTS.jsonl' if smoke else 'INPUTS.jsonl'))
    total=4 if smoke else 64;index=args.worker if smoke else args.batch*4+args.worker
    assigned=allrows[index::total];category='smoke' if smoke else 'benchmark'
    frozen=json.loads((HERE/'FROZEN.json').read_text());assert frozen['source_sha256']==c.sha(CHECKER)
    assert frozen['policy_sha256']==c.sha(HERE/'frozen/POLICY.json')
    if not smoke:assert len(list((HERE/'smoke').glob('*.json')))==8
    reader=pair(args.endpoint);policy=json.loads((HERE/'frozen/POLICY.json').read_text());corpora={}
    salt='356:'+os.environ['SLURM_JOB_ID']+':'+str(index)
    try:
        if smoke and index==0:validate(reader)
        warm=AdaptiveExecutor(reader,assigned[0],salt+':warm',corpora)
        try:
            for action in range(5):warm.route(action)
            c.atomic(HERE/'warm'/(args.phase+'_'+str(index)+'.json'),dict(discarded=True,trace=warm.trace))
        finally:warm.close()
        for row in assigned:
            path=HERE/category/c.stem(row)
            if path.exists():continue
            e=AdaptiveExecutor(reader,row,salt+':'+row['id'],corpora)
            try:result=e.adaptive(policy)
            finally:e.close()
            c.atomic(path,dict(id=row['id'],dataset=row['dataset'],complete=True,**result))
        if not smoke:
            for row in c.read(HERE/'TIMING_INPUTS.jsonl')[index::total]:
                path=HERE/'timing'/c.stem(row)
                if path.exists():continue
                order=['adaptive','check_refine','fusion'];random.Random('356:'+row['id']).shuffle(order);modes={}
                for method in order:
                    e=AdaptiveExecutor(reader,row,salt+':timing:'+method+':'+row['id'],corpora)
                    try:
                        if method=='adaptive':value=e.adaptive(policy)
                        elif method=='check_refine':value=e.check()
                        else:
                            tick=time.perf_counter();body=e.fusion();value=dict(answer=body,wall_seconds=time.perf_counter()-tick,trace=e.trace)
                        modes[method]=value
                    finally:e.close()
                c.atomic(path,dict(id=row['id'],modes=modes,complete=True))
    finally:reader.pool.shutdown();reader.cache_pool.shutdown()
    assert all((HERE/category/c.stem(r)).exists() for r in assigned)


def grade(args):
    from systems.b339_complete_model_suite.teacher import primary,primary_key
    from systems.b294_matched_fusion_control.grade import judge_module
    gold={r['question_id']:r['reference_answer'] for r in c.read(c.HERE/'GOLD.jsonl')};system=judge_module().SYSTEM
    sources=[('b354_gemma_original_plus_visual','teacher/primary'),('b349_updated_refine_suite','benchmark_teacher/primary'),
        ('b339_complete_model_suite','teacher/primary'),('b334_bge7','teacher/primary')]
    def one(row):
        r=json.loads((HERE/'benchmark'/c.stem(row)).read_text());body=r['answer']
        dest=HERE/'teacher/primary'/(primary_key(row,body)+'.json')
        if dest.exists():return
        prompt='Candidate type: final_answer\nQuestion: '+row['question']+'\nReference answer: '+gold[row['id']]+'\nCandidate:\n'+body
        expected=hashlib.sha256((system+prompt).encode()).hexdigest()
        for exp,folder in sources:
            src=c.ROOT/'experiments'/exp/folder/dest.name
            if src.exists():
                v=json.loads(src.read_text())
                if v.get('prompt_sha256')==expected and v.get('finish_reason','stop')=='stop' and all(type(v.get('judge',{}).get(k)) is bool for k in c.KEYS):os.link(src,dest);break
        primary(args.endpoint,row,gold[row['id']],body,dest)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(one,c.read(HERE/'INPUTS.jsonl')))


def report():
    from collections import Counter
    from systems.b339_complete_model_suite.teacher import primary_key
    rows0=c.read(HERE/'INPUTS.jsonl');totals=np.zeros(3,dtype=int);counts=Counter();checked=0
    frozen=json.loads((HERE/'FROZEN.json').read_text());assert frozen['source_sha256']==c.sha(CHECKER)
    for row in rows0:
        r=json.loads((HERE/'benchmark'/c.stem(row)).read_text());assert r['source_sha256']==frozen['source_sha256'] and r['policy_sha256']==frozen['policy_sha256']
        label=json.loads((HERE/'teacher/primary'/(primary_key(row,r['answer'])+'.json')).read_text())['judge']
        assert all(type(label[k]) is bool for k in c.KEYS);totals+=[int(label[k]) for k in c.KEYS]
        counts[r['action_name']]+=1;checked+=r['check_refine_executed']
    timings=[json.loads(p.read_text()) for p in (HERE/'timing').glob('*.json')];assert len(timings)==64
    timevalues={method:statistics.mean(r['modes'][method]['wall_seconds'] for r in timings) for method in ['adaptive','check_refine','fusion']}
    percentages=(100*totals/2271).tolist();avg=float(np.mean(percentages));policy=json.loads((HERE/'frozen/POLICY.json').read_text())
    result=dict(complete=True,n=2271,percentages=percentages,avg3=avg,timing_n=64,timing=timevalues,
        route_counts=dict(counts),check_refine_executed=checked,tree=policy['tree'],policy_accepted=policy['selected_index'] is not None,
        no_previous_adaptive_quality_floor=True,source_checker_unchanged=True)
    c.atomic(HERE/'RESULTS.json',result)
    old=json.loads((c.ROOT/'experiments/b339_complete_model_suite/RESULTS.json').read_text())['models'][FAMILY]
    keep=json.loads((c.ROOT/'experiments/b354_gemma_original_plus_visual/RESULTS.json').read_text())['methods']['three_draft_check_refine']['avg3']
    lines=['# Gemma Adaptive-Refine using three-draft Check-and-Refine','',
        'The frozen B354 source checker and joint-start refinement are unchanged. The previous five-route action set '
        'and public B324234 FIT/134 CAL policy data are used. Calibration does not require matching older Adaptive-Refine.', '',
        '| Method | Avg3 | Mean online seconds (64) |','|---|---:|---:|',
        f"| Three-draft Check-and-Refine | {keep:.2f} | {timevalues['check_refine']:.2f} |",
        f"| New Adaptive-Refine | {avg:.2f} | {timevalues['adaptive']:.2f} |",
        f"| Previous Adaptive-Refine | {old['adaptive_refine']['avg3']:.2f} | |",'',
        'Final route counts: '+str(dict(counts))+'. Tree: '+json.dumps(policy['tree'])+'.', '',
        'Quality covers all2,271 questions with the unchanged reference-conditioned local judge. Timing comes from '
        'independent actual calls on the same64-question panel. The generation-only development cost proxy excludes checker overhead; '
        'actual online timing includes it. This is an exploratory follow-up, not a fresh untouched test set.']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    import csv
    with (HERE/'RESULTS.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['model','n','strict','factual','complete','avg3','mean_online_seconds_64'])
        writer.writeheader();writer.writerow(dict(model=FAMILY,n=2271,strict=percentages[0],factual=percentages[1],complete=percentages[2],avg3=avg,mean_online_seconds_64=timevalues['adaptive']))
    from systems.b349_updated_refine_suite.comparison import main as comparison
    comparison()


def main(args):
    if args.phase in ['smoke','full']:collect(args)
    elif args.phase=='grade':grade(args)
    else:report()
