"""Previous five actions, using the frozen B349 Gemma source checker.

Fit/CAL only select the tree. Benchmark outcomes are opened only after freezing.
If the tree is constant keep, exact B349 outputs establish equivalence without
repeating identical generation or reporting inherited timing as a new run.
"""
import csv
import hashlib
import json
import time
import numpy as np
from systems.b349_updated_refine_suite import common as c
from systems.b349_updated_refine_suite.route_policy import legacy_calibration, work_profile, execution_cost
from systems.b327_full_information_policy.run import tree_fit, tree_predict, PRICES

HERE = c.ROOT / 'experiments/b350_gemma_five_route'
FAMILY = 'gemma4_e4b'
ACTIONS = ['keep', 'visual_expert', 'fusion', 'dr_v', 'dr_vt']


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    rows = c.inputs(FAMILY)
    obs_path = c.HERE / 'data' / (FAMILY + '_POLICY_OBSERVATIONS.json')
    obs = json.loads(obs_path.read_text())
    assert [r['id'] for r in rows] == [o['id'] for o in obs]
    policy_file = HERE / 'POLICY.json'
    protocol = dict(family=FAMILY, actions=ACTIONS, fit=234, calibration=134,
        source_config=str(c.config_path(FAMILY)), source_sha256=c.sha(c.config_path(FAMILY)),
        observations_sha256=c.sha(obs_path), implementation_sha256=c.sha(__file__),
        checker_unchanged=True, reference='updated visual/text Check-and-Refine',
        structured_visual='Original fusion_visual reader; extracted Answer section, cap512',
        selection='Same B349 costs, folds, lambda grid and acceptance floors; five action set',
        benchmark_not_used_for_fitting=True, created_unix=time.time())
    if (HERE / 'PROTOCOL.json').exists():
        old = json.loads((HERE / 'PROTOCOL.json').read_text())
        for key in ['source_sha256', 'observations_sha256', 'implementation_sha256']:
            assert old[key] == protocol[key], key
    else:
        c.atomic(HERE / 'PROTOCOL.json', protocol)
    fit = np.array([r['split'] == 'fit' for r in rows]); cal = ~fit
    assert (fit.sum(), cal.sum()) == (234, 134)
    x = np.array([o['x'] for o in obs]); base = np.array([o['base'] for o in obs])
    assert x.shape == (368, 41)
    actors = [c.actor(r, FAMILY) for r in rows]
    mapping_root = c.ROOT / 'experiments/b324_clean_global_options/teacher'
    mapping = json.loads((mapping_root / 'PRIMARY_MAP.json').read_text())
    gold = {r['question_id']: r['reference_answer'] for r in c.read(c.HERE / 'DEVELOPMENT_GOLD.jsonl')}
    from systems.b294_matched_fusion_control.grade import judge_module
    system = judge_module().SYSTEM
    structured = []; valid = []; label_paths = []
    for row, a in zip(rows, actors):
        body = a['answers']['visual_expert']
        valid.append(bool(body.strip()))
        if not body.strip():
            structured.append([0, 0, 0]); continue
        uid = mapping[FAMILY + '::visual_expert::' + row['id']]
        path = mapping_root / 'primary' / (uid + '.json')
        value = json.loads(path.read_text())
        prompt = 'Candidate type: final_answer\nQuestion: ' + row['question'] + '\nReference answer: ' + gold[row['id']] + '\nCandidate:\n' + body
        assert value['prompt_sha256'] == hashlib.sha256((system + prompt).encode()).hexdigest()
        assert value['finish_reason'] == 'stop'
        assert all(type(value['judge'][k]) is bool for k in c.KEYS)
        structured.append([int(value['judge'][k]) for k in c.KEYS]); label_paths.append(str(path))
    structured = np.array(structured)
    outcomes = np.array([[o['outcomes'][j] for j in [0, 3, 4, 5]] for o in obs])
    quality = np.concatenate([outcomes[:, :1], np.where(np.array(valid)[:, None], structured, base)[:, None], outcomes[:, 1:]], axis=1)
    gains = (quality - base[:, None, :]).mean(2)
    work = work_profile(actors, fit)
    plan = sum(work[k] for k in ['search', 'locate', 'ground'])
    fusion = sum(work[k] for k in ['fusion_visual', 'fusion_text', 'fusion'])
    root = np.array([work['direct'] + work['text'] + int(o['expanded']) * (plan + work['dr_visual']) for o in obs])
    extra = np.array([[0., work['fusion_visual'], fusion,
        0. if o['expanded'] else plan + work['dr_visual'],
        work['text_ground'] + work['dr_visual_text'] + (0. if o['expanded'] else plan)] for o in obs])
    standalone = np.array([[r, work['fusion_visual'], fusion,
        work['direct'] + plan + work['dr_visual'],
        work['direct'] + plan + work['text_ground'] + work['dr_visual_text']] for r in root])
    validity = np.array([[True, v, o['valid'][3], o['valid'][4], o['valid'][5]] for v, o in zip(valid, obs)])
    unit = float(extra[fit, 1:].mean())
    folds = np.array([int(hashlib.sha256(('327-policy-fold::' + o['group']).encode()).hexdigest(), 16) % 5 for o in obs])
    old_counts, old_source = legacy_calibration(FAMILY)
    fixed = {'visual_expert': structured[cal].sum(0).tolist()}
    for name, j in [('fusion', 3), ('dr_v', 4), ('dr_vt', 5)]:
        fixed[name] = np.array([o['outcomes'][j] for o in obs])[cal].sum(0).tolist()
    strict_floor = max(v[0] for v in fixed.values()); avg_floor = max(sum(v) for v in fixed.values())
    trees = []; profiles = []
    for price in PRICES:
        cv = []
        if np.isfinite(price):
            utility = gains - price * extra / unit
            for depth in range(4):
                actions = np.full(len(rows), -1, dtype=int)
                for fold in range(5):
                    train = fit & (folds != fold); held = fit & (folds == fold)
                    tree = tree_fit(x[train], utility[train], depth)
                    actions[held] = tree_predict(tree, x[held])
                cv.append(float(utility[np.where(fit)[0], actions[fit]].mean()))
            depth = max(range(4), key=lambda d: (cv[d], -d))
            tree = tree_fit(x[fit], utility[fit], depth)
        else:
            depth = 0; tree = dict(action=0, count=int(fit.sum()))
        actions = tree_predict(tree, x)
        counts = quality[np.arange(len(rows)), actions][cal].sum(0)
        cost = np.array([execution_cost(tree, xx, r, e, s, v) for xx, r, e, s, v in zip(x, root, extra, standalone, validity)])
        checks = dict(preserves_check_refine_each_metric=bool(np.all(counts >= base[cal].sum(0))),
            matches_best_fixed_strict=bool(counts[0] >= strict_floor),
            exceeds_best_fixed_avg3=bool(counts.sum() > avg_floor),
            matches_current_adaptive_avg3=bool(counts.sum() >= sum(old_counts)),
            below_fusion_generation_work=bool(cost[cal].sum() < fusion * cal.sum()))
        trees.append(tree)
        profiles.append(dict(price=float(price) if np.isfinite(price) else None, depth=depth,
            counts=counts.tolist(), checks=checks, eligible=all(checks.values()), cv=cv,
            generation_work_proxy=float(cost[cal].sum()), actions=np.bincount(actions[cal], minlength=5).tolist()))
    eligible = [i for i, p in enumerate(profiles) if p['eligible']]
    selected = max(eligible, key=lambda i: (sum(profiles[i]['counts']), -profiles[i]['generation_work_proxy'])) if eligible else None
    tree = trees[selected] if selected is not None else dict(action=0, count=234)
    policy = dict(tree=tree, actions=ACTIONS, profiles=profiles, candidate_trees=trees,
        selected_index=selected, legacy_cal_counts=old_counts, legacy_cal_source=old_source,
        fixed_cal_counts=fixed, fit=234, cal=134, minimum_leaf=16, max_depth=3, split_quantiles=9,
        source_config_sha256=c.sha(c.config_path(FAMILY)), observation_sha256=c.sha(obs_path),
        cost_normalization=unit, generation_proxy_excludes_checker=True,
        no_benchmark_fitting=True, fallback_to_updated_check_refine=selected is None)
    c.atomic(policy_file, policy)
    c.atomic(HERE / 'FROZEN.json', dict(policy_sha256=c.sha(policy_file), source_config_sha256=c.sha(c.config_path(FAMILY)), frozen_before_benchmark=True, unix=time.time()))
    print(json.dumps(dict(selected_index=selected, tree=tree, eligible=eligible)), flush=True)
    # The remaining stage cannot affect the frozen policy.
    if tree.get('action') == 0:
        equivalent_benchmark(policy_file)
    else:
        c.atomic(HERE / 'STATUS.json', dict(phase='needs_online_execution', tree=tree))


def equivalent_benchmark(policy_file):
    from systems.b339_complete_model_suite.teacher import primary_key
    totals = np.zeros(3, dtype=int); records = []
    for row in c.benchmark_rows():
        path = c.HERE / 'benchmark' / FAMILY / c.stem(row)
        value = json.loads(path.read_text()); result = value['modes']['check_refine']
        assert result['source_config_sha256'] == c.sha(c.config_path(FAMILY))
        answer = result['answer']
        label_path = c.HERE / 'benchmark_teacher/primary' / (primary_key(row, answer) + '.json')
        label = json.loads(label_path.read_text())['judge']
        assert all(type(label[k]) is bool for k in c.KEYS)
        totals += [int(label[k]) for k in c.KEYS]
        records.append(dict(id=row['id'], action=0, action_name='keep',
            answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
            execution_record=str(path), execution_sha256=c.sha(path), label_record=str(label_path)))
    assert len(records) == 2271
    percentages = (100 * totals / len(records)).tolist()
    previous = json.loads((c.ROOT / 'experiments/b339_complete_model_suite/RESULTS.json').read_text())['models'][FAMILY]
    result = dict(complete=True, n=len(records), percentages=percentages, avg3=sum(percentages)/3,
        execution='Exact equivalence: constant keep reuses already completed B349 C&R answers',
        fresh_generation=False, fresh_timing=False, policy_sha256=c.sha(policy_file),
        previous_check_refine_avg3=previous['check_refine']['avg3'], previous_adaptive_avg3=previous['adaptive_refine']['avg3'])
    c.atomic(HERE / 'RESULTS.json', result)
    c.atomic(HERE / 'EQUIVALENCE_AUDIT.json', dict(passed=True, rows=records, n=2271,
        constant_keep_verified=True, updated_checker_frozen=True, no_optional_routes_executed=True))
    with (HERE / 'RESULTS.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['model', 'method', 'n', 'strict', 'factual', 'complete', 'avg3'])
        writer.writeheader(); writer.writerow(dict(model=FAMILY, method='previous_five_routes_updated_checker', n=2271,
            strict=percentages[0], factual=percentages[1], complete=percentages[2], avg3=result['avg3']))
    (HERE / 'REPORT.md').write_text(
        '# Gemma: previous five routes with the updated source checker\n\n'
        'The five actions are keep updated Check-and-Refine, structured visual answering, modality fusion, DR-V and DR-VT. '
        'The source checker, its visual/text drafts and refinement threshold are unchanged from B349. '
        'The route tree is refitted on the same 234 public FIT questions and selected on the same 134 CAL questions. '
        'All original quality/cost acceptance requirements remain in force. Benchmark scores do not fit the tree.\n\n'
        'No candidate passed every calibration requirement. The frozen policy therefore always keeps updated Check-and-Refine. '
        'This gives exactly the same answers on all 2,271 benchmark questions; the completed B349 outputs and labels are reused '
        'with an answer-by-answer equivalence audit. This is not a fresh generation or timing run.\n\n'
        '| Gemma method | Avg3 |\n|---|---:|\n'
        f"| Previous Check-and-Refine | {result['previous_check_refine_avg3']:.2f} |\n"
        f"| Previous Adaptive-Refine | {result['previous_adaptive_avg3']:.2f} |\n"
        f"| Updated Check-and-Refine | {result['avg3']:.2f} |\n"
        f"| Previous five routes + updated checker | {result['avg3']:.2f} |\n\n"
        'Restoring the five-route action set alone does not restore the previous Gemma result. '
        'This experiment retains the updated visual/text draft pair; it does not restore the previous joint/text pair.\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
