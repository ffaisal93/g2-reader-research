import argparse
import fcntl
import math
import os
import time
from types import SimpleNamespace
from systems.b348_selected_draft_refinement.common import *


def time_left():
    return time.time() < float(os.environ.get('SLURM_JOB_END_TIME', 'inf'))-150


def generate(args):
    from systems.b329_split_vllm_critic.run import Split
    system = (HERE/'EDITOR_SYSTEM.txt').read_text()
    pair = SimpleNamespace(endpoint=args.endpoint, cache_salt='348:setup')
    for row in inputs(args.family)[args.worker::8]:
        if not time_left(): return
        req = json.loads((HERE/'generation'/args.family/('request_'+stem(row))).read_text())
        assert hashlib.sha256(system.encode()).hexdigest() == req['system_sha256']
        dest = HERE/'generation'/args.family/stem(row)
        value = json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'], arms={})
        for arm in ARMS:
            if arm in value['arms']: continue
            pair.cache_salt = '348:'+args.family+':'+row['id']+':'+arm
            response = Split.call(pair, 0, arm, system, req['users'][arm], None, 512)
            value['arms'][arm] = response
            value['complete'] = len(value['arms']) == len(ARMS)
            atomic(dest, value)


def score(args):
    from systems.b345_candidate_checker_retraining.critic import make_pair, source_state
    from systems.b323_drvt_completion.run import parse_answer
    rows = inputs(args.family)[args.worker::8]
    pending = [r for r in rows if not (HERE/'full'/args.family/stem(r)).exists()]
    if not pending: return
    while not any((HERE/'generation'/args.family/stem(r)).exists() for r in pending):
        if not time_left(): return
        time.sleep(2)
    key = checker_key(args.family)
    manifest = json.loads((HERE/'MANIFEST.json').read_text())
    assert sha(config_path(key)) == manifest['configs'][args.family]['sha256']
    pair = make_pair(key, 'no-generator-endpoint-for-scoring')
    checked_parity = False
    try:
        for row in pending:
            if not time_left(): return
            genpath = HERE/'generation'/args.family/stem(row)
            while not genpath.exists() or not json.loads(genpath.read_text()).get('complete'):
                if not time_left(): return
                time.sleep(2)
            old = base_record(args.family, row)
            mode = old['modes'][VARIANT]
            assert old['source_config_sha256'] == manifest['configs'][args.family]['sha256']
            assert mode['initial_selected']=='text' and mode['refinement_executed']
            req = json.loads((HERE/'generation'/args.family/('request_'+stem(row))).read_text())
            assert sha(OLD/'replay/full'/args.family/stem(row)) == req['baseline_record_sha256']
            source = source_state(pair.root, pair.adapted, row, key)
            scores = dict(old['scores'])
            parity = None
            if not checked_parity:
                differences = {}
                for arm in ['visual', 'text']:
                    body = old['answers'][arm]
                    fresh = pair.verify(source, row['question'], body, 'anchor_parity')
                    previous = scores[body]
                    differences[arm] = max(abs(fresh['ranking_score']-previous['ranking_score']),
                        max(abs(a-b) for a,b in zip(fresh['quality_probabilities'], previous['quality_probabilities'])))
                assert max(differences.values()) < 1e-4, differences
                parity = differences
                checked_parity = True
            generation = json.loads(genpath.read_text())
            outcomes = {}
            for arm in ARMS:
                anchor = 'visual' if arm=='neutral_visual' else 'text'
                body = parse_answer(generation['arms'][arm]['answer']) or old['answers'][anchor]
                reused = body in scores
                if not reused:
                    score_value = pair.verify(source, row['question'], body, arm+'_verification')
                    score_value.pop('hidden', None)
                    assert math.isfinite(score_value['ranking_score'])
                    assert all(0 <= p <= 1 for p in score_value['quality_probabilities'])
                    scores[body] = score_value
                selected, final = chosen(old['answers'], scores, body)
                outcomes[arm] = dict(revision=body, selected=selected, answer=final,
                    anchor=anchor, score_reused_identical_answer=reused,
                    empty_revision_fallback=not bool(parse_answer(generation['arms'][arm]['answer'])))
            del source
            atomic(HERE/'full'/args.family/stem(row), dict(id=row['id'], family=args.family,
                dataset=row['dataset'], outcomes=outcomes, scores=scores, parity=parity, worker=args.worker,
                original_final=mode['answer'], original_selected=mode['selected'],
                initial_answers={a:old['answers'][a] for a in ['visual','text']},
                source_config_sha256=sha(config_path(key)), reference_blind=True,
                checker_and_threshold_unchanged=True, complete=True))
    finally:
        pair.pool.shutdown(); pair.cache_pool.shutdown()


def grade(args):
    from systems.b345_candidate_checker_retraining.grade import primary
    from systems.b339_complete_model_suite.teacher import primary_key
    from systems.b294_matched_fusion_control.grade import judge_module
    from concurrent.futures import ThreadPoolExecutor
    gold = {r['question_id']:r for r in read(HERE/'GOLD.jsonl')}
    judge_system = judge_module().SYSTEM

    def one(row):
        path = HERE/'full'/args.family/stem(row)
        while not path.exists():
            if not time_left(): return
            time.sleep(2)
        r = json.loads(path.read_text())
        bodies = set(r['initial_answers'].values()) | {r['original_final']}
        bodies |= {v[k] for v in r['outcomes'].values() for k in ['revision','answer']}
        reference = gold[row['id']]['reference_answer']
        for body in sorted(bodies):
            if not time_left(): return
            dest = HERE/'teacher/primary'/(primary_key(row,body)+'.json')
            with (HERE/'teacher'/('label_'+dest.name+'.lock')).open('a') as guard:
                fcntl.flock(guard,fcntl.LOCK_EX)
                if dest.exists(): continue
                prompt = 'Candidate type: final_answer\nQuestion: '+row['question']+'\nReference answer: '+reference+'\nCandidate:\n'+body
                expected = hashlib.sha256((judge_system+prompt).encode()).hexdigest()
                for name in ['b347_visual_text_confirmation','b345_candidate_checker_retraining','b344_check_refine_candidate_pilot']:
                    cached = ROOT/'experiments'/name/'teacher/primary'/dest.name
                    if not cached.exists(): continue
                    v = json.loads(cached.read_text())
                    if v.get('prompt_sha256')==expected and v.get('finish_reason','stop')=='stop' and all(type(v.get('judge',{}).get(k)) is bool for k in KEYS):
                        try: os.link(cached,dest)
                        except FileExistsError: pass
                        break
                primary(args.endpoint,row,reference,body,dest)
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(one,inputs(args.family)))
    for row in inputs(args.family):
        path=HERE/'full'/args.family/stem(row)
        if not path.exists(): return
        r=json.loads(path.read_text())
        bodies=set(r['initial_answers'].values()) | {r['original_final']} | {v[k] for v in r['outcomes'].values() for k in ['revision','answer']}
        for body in bodies:
            path=HERE/'teacher/primary'/(primary_key(row,body)+'.json')
            if not path.exists(): return
            assert all(type(json.loads(path.read_text())['judge'].get(k)) is bool for k in KEYS)
    atomic(HERE/'teacher'/('COMPLETE_'+args.family+'.json'),dict(complete=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['generate','score','grade'])
    p.add_argument('--family',required=True);p.add_argument('--worker',type=int,default=0);p.add_argument('--endpoint')
    args=p.parse_args();globals()[args.phase](args)
