"""Controlled three-draft Gemma experiment with the frozen B349 checker."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
import time
import numpy as np
from systems.b349_updated_refine_suite import common as c

HERE = c.ROOT / 'experiments/b353_gemma_three_joint_refine'
FAMILY = 'gemma4_e4b'
INITIAL = ['joint', 'visual', 'text']
ROLES = INITIAL + ['refined']


def choose(roles, answers, scores):
    available = [r for r in roles if answers[r].strip()] or [roles[0]]
    return max(available, key=lambda r: (scores[answers[r]]['ranking_score'], -roles.index(r)))


def prepare():
    for n in ['dev_scores', 'benchmark', 'smoke', 'locks', 'teacher/primary', 'warm', 'technical', 'runtime']:
        (HERE / n).mkdir(parents=True, exist_ok=True)
    if (HERE / 'PROTOCOL.json').exists():
        assert json.loads((HERE / 'PROTOCOL.json').read_text())['source_config_sha256'] == c.sha(c.config_path(FAMILY))
        return
    rows = c.benchmark_rows()
    smoke = sorted(rows, key=lambda r: hashlib.sha256(('353-smoke:' + r['id']).encode()).hexdigest())[:8]
    (HERE / 'SMOKE_INPUTS.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in smoke))
    c.atomic(HERE / 'PROTOCOL.json', dict(initial_candidates=INITIAL, refinement='Search/Locate/Ground and joint-start Edit',
        source_config=str(c.config_path(FAMILY)), source_config_sha256=c.sha(c.config_path(FAMILY)),
        source_weights_unchanged=True, checker_not_retrained_on_joint_candidates=True,
        purpose='Isolate adding a joint draft with the updated checker; not a separately retrained three-draft checker',
        source_prefix='Question + original retrieved images and text, shared across candidates',
        threshold_selection='134 public CAL questions; maximize Avg3 then strict correctness then fewer refinements',
        no_legacy_quality_floor=True, candidate_caps=dict(joint=512, visual=256, text=512),
        tie_order=INITIAL + ['refined'], empty_revision_fallback='joint draft',
        initial_scores='All three scored with identical frozen quality/ranking heads',
        final_selection='Highest ranking among initial drafts and conditional revision',
        benchmark_n=2271, benchmark_labels_not_used_for_fitting=True,
        development_refinement_outputs='Exact original public-development joint-start refinement actor outputs',
        benchmark_execution='Fresh generation, not stored-answer replay', unix=time.time()))


def make_pair(endpoint):
    from systems.b349_updated_refine_suite.critic import make_pair as factory
    pair = factory(FAMILY, endpoint)
    assert c.sha(c.config_path(FAMILY)) == json.loads((HERE / 'PROTOCOL.json').read_text())['source_config_sha256']
    return pair


def dev(args):
    from systems.b349_updated_refine_suite.critic import source_state
    rows = [r for r in c.inputs(FAMILY) if r['split'] == 'cal'][args.worker::8]
    pair = make_pair('http://127.0.0.1:1')
    try:
        for row in rows:
            path = HERE / 'dev_scores' / c.stem(row)
            if path.exists(): continue
            a = c.actor(row, FAMILY); state = source_state(pair.root, pair.adapted, row, FAMILY)
            scores = {}
            for role in ROLES:
                body = a['answers'][role]
                if body not in scores:
                    v = pair.verify(state, row['question'], body, 'three_draft_calibration')
                    v.pop('hidden', None); scores[body] = v
            if args.worker == 0 and row == rows[0]:
                import torch
                from scipy.special import expit
                path0 = c.HERE / 'features' / FAMILY / c.stem(row)
                meta = json.loads(path0.read_text())
                assert c.sha(path0.with_suffix('.npz')) == meta['feature_sha256']
                arrays = np.load(path0.with_suffix('.npz'))[pair.config['feature']]
                head = torch.load(pair.config['absolute_head'], map_location='cpu', weights_only=True)
                ranking = torch.load(pair.config['ranking_head'], map_location='cpu', weights_only=True)
                errors = {}
                for role in ['visual', 'text']:
                    h = np.asarray(arrays[meta['arm_indices'][role]], dtype=np.float64)
                    observed = scores[a['answers'][role]]
                    q = expit(h @ head['weight'].numpy().T + head['bias'].numpy())
                    rank = float(np.mean(h @ ranking['weight'].numpy().T + ranking['bias'].numpy()))
                    errors[role] = max(float(np.max(np.abs(q-observed['quality_probabilities']))), abs(rank-observed['ranking_score']))
                assert max(errors.values()) < 1e-4, errors
                c.atomic(HERE / 'technical/PARITY.json', dict(passed=True, errors=errors, public_cal_only=True))
            del state
            c.atomic(path, dict(id=row['id'], answers={r:a['answers'][r] for r in ROLES},
                scores=scores, source_config_sha256=c.sha(c.config_path(FAMILY))))
    finally:
        pair.pool.shutdown(); pair.cache_pool.shutdown()
    assert all((HERE / 'dev_scores' / c.stem(r)).exists() for r in rows)


def calibrate():
    from systems.b349_updated_refine_suite.postfit import primary_quality
    assert json.loads((HERE / 'technical/PARITY.json').read_text())['passed']
    rows = [r for r in c.inputs(FAMILY) if r['split'] == 'cal']; assert len(rows) == 134
    data = [json.loads((HERE / 'dev_scores' / c.stem(r)).read_text()) for r in rows]
    gap = []; initial = []; labels = []
    for row, record in zip(rows, data):
        chosen = choose(INITIAL, record['answers'], record['scores']); initial.append(chosen)
        gap.append(record['scores'][record['answers'][chosen]]['minimum_quality'])
        labels.append({role: primary_quality(row, record['answers'][role]) for role in ROLES})
    unique = sorted(set(gap)); thresholds = [0.] + [a + (b-a)/2 for a,b in zip(unique[:-1],unique[1:])] + [unique[-1]+1]
    profiles = []
    for threshold in thresholds:
        totals = np.zeros(3, dtype=int); expanded = 0
        for i, record in enumerate(data):
            needs = gap[i] < threshold; expanded += needs
            roles = ROLES if needs else INITIAL
            selected = choose(roles, record['answers'], record['scores'])
            totals += labels[i][selected]
        profiles.append(dict(threshold=threshold, counts=totals.tolist(), refinements=int(expanded)))
    best = max(profiles, key=lambda p:(sum(p['counts']), p['counts'][0], -p['refinements'], -p['threshold']))
    c.atomic(HERE / 'CALIBRATION.json', dict(chosen=best, profiles=profiles, n=134,
        source_config_sha256=c.sha(c.config_path(FAMILY)), checker_weights_unchanged=True,
        calibrated_before_benchmark=True, no_legacy_quality_acceptance_requirement=True))
    c.atomic(HERE / 'FROZEN.json', dict(source_sha256=c.sha(c.config_path(FAMILY)),
        calibration_sha256=c.sha(HERE / 'CALIBRATION.json'), threshold=best['threshold'],
        implementation_sha256=c.sha(__file__), unix=time.time()))
    print(json.dumps(best), flush=True)


def process(pair, row, salt, threshold):
    from systems.b349_updated_refine_suite.execution import Executor
    from systems.b349_updated_refine_suite.critic import source_state
    from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
    from systems.b139_shared_prefix_controller.run import context
    e = Executor(pair, row, salt, {})
    tick = time.perf_counter()
    try:
        source = pair.cache_pool.submit(source_state, pair.root, pair.adapted, row, FAMILY)
        j = e.pool.submit(e.call, 'joint', VISUAL_PRIORITY, 'Question: ' + row['question'] +
            '\n\nRetrieved supporting text chunks:\n' + context(row['policy_chunks']), row['candidate_pages'], 512)
        v = e.pool.submit(e.visual); t = e.pool.submit(e.text)
        answers = dict(joint=j.result()['answer'], visual=v.result()['answer'], text=t.result()['answer'])
        state = source.result(); scores = {}
        def score(body):
            if body not in scores:
                value = pair.verify(state, row['question'], body, 'three_draft_source_check')
                value.pop('hidden', None)
                assert math.isfinite(value['ranking_score'])
                assert all(0 <= p <= 1 for p in value['quality_probabilities'])
                scores[body] = value
            return scores[body]
        for body in answers.values(): score(body)
        initial = choose(INITIAL, answers, scores)
        expanded = score(answers[initial])['minimum_quality'] < threshold
        fixed_pair = choose(['visual','text'], answers, scores)
        fixed_three = initial
        empty = False
        if expanded:
            from systems.b139_shared_prefix_controller.run import BASE_SYSTEM, answer as parse_revision
            search = e.search(); note = e.visual_note(search)
            raw = e.call('joint_refined', BASE_SYSTEM, 'Original question:\n' + row['question'] +
                '\n\nDirect answer draft from images and supporting text:\n' + answers['joint'] +
                '\n\nGrounded visual evidence note:\n' + note['answer'])
            revision = parse_revision(raw['answer']); empty = not revision.strip()
            answers['refined'] = revision or answers['joint']; score(answers['refined'])
        selected = choose(INITIAL + (['refined'] if expanded else []), answers, scores)
        del state
        return dict(answer=answers[selected], initial_selected=initial, selected=selected,
            drafts=answers, scores=scores, refinement_executed=bool(expanded), threshold=threshold,
            empty_revision_fallback=empty, trace=e.trace, wall_seconds=time.perf_counter()-tick,
            same_call_controls=dict(fixed_two_drafts=answers[fixed_pair], fixed_three_drafts=answers[fixed_three]),
            source_sha256=c.sha(c.config_path(FAMILY)), calibration_sha256=c.sha(HERE / 'CALIBRATION.json'),
            no_online_reference_or_teacher=True, cached_source_shared=True, complete=True)
    finally: e.close()


def full(args):
    smoke = args.phase == 'smoke'; folder = HERE / ('smoke' if smoke else 'benchmark')
    allrows = c.read(HERE / 'SMOKE_INPUTS.jsonl') if smoke else c.benchmark_rows()
    workers = 4 if smoke else 64
    index = args.worker if smoke else args.batch*4+args.worker
    rows = allrows[index::workers]
    freeze = json.loads((HERE / 'FROZEN.json').read_text())
    assert freeze['calibration_sha256'] == c.sha(HERE / 'CALIBRATION.json')
    assert freeze['source_sha256'] == c.sha(c.config_path(FAMILY))
    if not smoke:
        assert len(list((HERE / 'smoke').glob('*.json'))) == 8
    pair = make_pair(args.endpoint)
    salt = '353:' + os.environ['SLURM_JOB_ID'] + ':' + str(index)
    try:
        warm = process(pair, rows[0], salt+':warm', freeze['threshold'])
        c.atomic(HERE / 'warm' / (args.phase+'_'+str(args.batch)+'_'+str(args.worker)+'.json'),
            dict(discarded=True, result=warm))
        for row in rows:
            path = folder / c.stem(row)
            if path.exists(): continue
            with (HERE / 'locks' / (c.stem(row)+'.lock')).open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if path.exists(): continue
                result = process(pair, row, salt+':'+row['id'], freeze['threshold'])
                c.atomic(path, dict(id=row['id'], dataset=row['dataset'], **result))
                print(json.dumps(dict(id=row['id'], selected=result['selected'], expanded=result['refinement_executed'])), flush=True)
    finally:
        pair.pool.shutdown(); pair.cache_pool.shutdown()
    assert all((folder / c.stem(r)).exists() for r in rows)


def grade(args):
    from systems.b339_complete_model_suite.teacher import primary, primary_key
    from systems.b294_matched_fusion_control.grade import judge_module
    rows = c.benchmark_rows()[args.batch::2]
    gold = {r['question_id']: r['reference_answer'] for r in c.read(c.HERE / 'GOLD.jsonl')}
    system = judge_module().SYSTEM
    def one(row):
        record = json.loads((HERE / 'benchmark' / c.stem(row)).read_text())
        bodies = set(record['drafts'].values()) | {record['answer']}
        for body in bodies:
            path = HERE / 'teacher/primary' / (primary_key(row, body)+'.json')
            with (HERE / 'locks' / ('grade_'+path.name+'.lock')).open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if path.exists(): continue
                prompt = 'Candidate type: final_answer\nQuestion: '+row['question']+'\nReference answer: '+gold[row['id']]+'\nCandidate:\n'+body
                expected = hashlib.sha256((system+prompt).encode()).hexdigest()
                for exp, sub in [('b349_updated_refine_suite','benchmark_teacher/primary'),
                        ('b339_complete_model_suite','teacher/primary'),('b334_bge7','teacher/primary')]:
                    src = c.ROOT / 'experiments' / exp / sub / path.name
                    if src.exists():
                        value = json.loads(src.read_text())
                        if value.get('prompt_sha256') == expected and value.get('finish_reason','stop') == 'stop' and all(type(value.get('judge',{}).get(k)) is bool for k in c.KEYS):
                            os.link(src,path); break
                primary(args.endpoint, row, gold[row['id']], body, path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(one,rows))
    c.atomic(HERE / 'teacher' / ('COMPLETE_'+str(args.batch)+'.json'),dict(complete=True))


def report():
    from collections import Counter
    from systems.b339_complete_model_suite.teacher import primary_key
    rows = c.benchmark_rows(); metrics = {k: np.zeros(3,dtype=int) for k in ['three_draft_check_refine','fixed_two_drafts','fixed_three_drafts']}
    selected = Counter(); refinements = 0
    for row in rows:
        r = json.loads((HERE / 'benchmark' / c.stem(row)).read_text())
        selected[r['selected']] += 1; refinements += r['refinement_executed']
        bodies = dict(three_draft_check_refine=r['answer'], **r['same_call_controls'])
        for method, body in bodies.items():
            label = json.loads((HERE / 'teacher/primary' / (primary_key(row,body)+'.json')).read_text())['judge']
            assert all(type(label[k]) is bool for k in c.KEYS)
            metrics[method] += [int(label[k]) for k in c.KEYS]
    results = {k:dict(n=2271,percentages=(100*v/2271).tolist(),avg3=float(100*v.mean()/2271)) for k,v in metrics.items()}
    c.atomic(HERE / 'RESULTS.json',dict(complete=True,methods=results,selected=dict(selected),refinements=refinements,
        frozen_checker_not_retrained=True, independent_experiment=True, no_benchmark_fitting=True))
    lines=['# Gemma three-draft Check-and-Refine','',
        'Joint, visual and textual drafts are generated and scored by the frozen updated checker. '
        'Only the refinement threshold is recalibrated on 134 public development questions. '
        'The checker has not been retrained to include joint candidates. Conditional refinement uses the joint draft. '
        'Two- and three-draft selection-only controls use the exact same draft calls.', '',
        '| Method | N | Strict | Factual | Complete | Avg3 |','|---|---:|---:|---:|---:|---:|']
    for k,v in results.items(): lines.append('| '+k+' | 2271 | '+' | '.join(f'{x:.2f}' for x in v['percentages']+[v['avg3']])+' |')
    lines+=['', 'Final selections: '+str(dict(selected))+'. Refinements: '+str(refinements)+'.', '',
        'This is an exploratory follow-up motivated by earlier benchmark diagnostics. No test labels select the threshold.']
    (HERE / 'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(results),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','dev','calibrate','smoke','full','grade','report'])
    p.add_argument('--worker',type=int,default=0);p.add_argument('--batch',type=int,default=0);p.add_argument('--endpoint',default='')
    args=p.parse_args()
    if args.phase=='prepare':prepare()
    elif args.phase=='dev':dev(args)
    elif args.phase=='calibrate':calibrate()
    elif args.phase in ['smoke','full']:full(args)
    elif args.phase=='grade':grade(args)
    else:report()
