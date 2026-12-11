"""Blinded paired sensitivity, both candidate orders; never used to train a gate."""
import argparse,concurrent.futures,hashlib,importlib.util,json
import numpy as np
from systems.b190_budget512_confirmation.data import ROOT,HERE,SOURCE,KEYS
from systems.b156_native_source_clean_policy.native import atomic,read
SYSTEM='You are a strict evaluation judge. Independently compare each candidate final answer with the question and reference. correct means semantically correct and complete; factually_correct means no material false claim; complete means answers every requested part. Grade each candidate independently, even if they agree. Return only JSON with keys A and B, each containing Boolean fields correct, factually_correct, complete. Do not prefer a candidate because of its order, length, or writing style.'

def prepare():
    gold={r['question_id']:r for r in read(SOURCE/'splits/confirmation/diagnostic.jsonl')};req=[];same=0
    for p in sorted((HERE/'confirmation_serving/q3').glob('*.json')):
        r=json.loads(p.read_text());a=r['modes']['adaptive']['answer'].strip();b=r['modes']['always_reference']['answer'].strip()
        if a==b:same+=1;continue
        for reverse in [False,True]:
            uid=hashlib.sha256((r['id']+str(reverse)).encode()).hexdigest();g=gold[r['id']]
            req.append(dict(uid=uid,id=r['id'],reverse=reverse,question=g['question'],reference=g['reference_answer'],A=b if reverse else a,B=a if reverse else b))
    # Paired IDs alone do not bind candidate text. Reuse a pair only after
    # exact ordered question/reference/A/B identity has been checked.
    import os
    oldroot=ROOT/'experiments/b178_solver_prefill_value'
    oldfile=oldroot/'confirmation_paired/INPUTS.json'
    if oldfile.exists():
        prior={r['uid']:r for r in json.loads(oldfile.read_text())['requests']}
        for r in req:
            old=prior.get(r['uid'])
            if old and all(old[k]==r[k] for k in ['question','reference','A','B']):
                src=oldroot/'confirmation_paired/grades'/(r['uid']+'.json');dest=HERE/'confirmation_paired/grades'/(r['uid']+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
                if src.exists() and not dest.exists():os.link(src,dest)
    atomic(HERE/'confirmation_paired/INPUTS.json',dict(requests=req,identical_answers=same,questions=200,weights_and_threshold_unchanged=True))

def judge():
    spec=importlib.util.spec_from_file_location('judge_base',ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    inputs=json.loads((HERE/'confirmation_paired/INPUTS.json').read_text())
    def call(r):
        dest=HERE/'confirmation_paired/grades'/(r['uid']+'.json')
        if dest.exists():return
        user='Question: '+r['question']+'\nReference answer: '+r['reference']+'\nCandidate A:\n'+r['A']+'\nCandidate B:\n'+r['B']
        payload=mod.post('http://127.0.0.1:8000/v1/chat/completions',dict(model='Qwen3.5-27B',messages=[dict(role='system',content=SYSTEM),dict(role='user',content=user)],temperature=0,max_tokens=192,chat_template_kwargs=dict(enable_thinking=False),response_format=dict(type='json_object')))
        c=payload['choices'][0];raw=c['message']['content'];v=json.loads(raw)
        assert c['finish_reason']=='stop' and all(isinstance(v[a][k],bool) for a in ['A','B'] for k in KEYS),(r['uid'],raw)
        atomic(dest,dict(id=r['id'],reverse=r['reverse'],judge=v,raw=raw,usage=payload.get('usage'),prompt_sha256=hashlib.sha256((SYSTEM+user).encode()).hexdigest()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:list(pool.map(call,inputs['requests']))

def report():
    inp=json.loads((HERE/'confirmation_paired/INPUTS.json').read_text());sums={False:np.zeros(3),True:np.zeros(3)};by={}
    for r in inp['requests']:
        g=json.loads((HERE/'confirmation_paired/grades'/(r['uid']+'.json')).read_text())['judge'];d=np.asarray([int(g['A'][k])-int(g['B'][k]) for k in KEYS]);d=-d if r['reverse'] else d
        sums[r['reverse']]+=d;by.setdefault(r['id'],[]).append(d)
    means={str(k):dict(zip(KEYS,(100*v/inp['questions']).tolist())) for k,v in sums.items()}
    atomic(HERE/'CONFIRMATION_PAIRED_SENSITIVITY.json',dict(questions=inp['questions'],identical_answer_pairs=inp['identical_answers'],different_answer_pairs=len(by),calls=len(inp['requests']),delta_pp_by_candidate_order=means,
        both_orders_point_nondegradation_1pp=bool(all((v*100/inp['questions']>=-1).all() for v in sums.values())),
        order_sensitive_metric_cases=sum(not np.array_equal(v[0],v[1]) for v in by.values()),method_and_family_names_hidden=True,teacher_offline_only=True,confirmation_used=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','judge','report']);a=p.parse_args();globals()[a.phase]()
