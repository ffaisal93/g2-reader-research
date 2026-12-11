"""One fixed signed-gain forecaster recipe; no benchmark inputs or labels.

Observed SCOPE states predict the realized effect of returning a fallback.
Future candidate states/answers are targets only and never gate inputs.
CAL remains development; passing it still requires fresh confirmation/timing.
"""
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from systems.b324_clean_global_options.run import HERE, ROOT, ARMS, FAMILIES
from systems.b323_drvt_completion.run import read, atomic, sha

OPTIONS = ['visual_expert', 'fusion', 'dr_visual', 'dr_visual_text']
KEYS = ['correct', 'factually_correct', 'complete']


def provenance(row):
    def document(value):
        text = str(value).removeprefix('all::')
        arxiv = re.search(r'\d{4}\.\d{4,5}(?:v\d+)?', text)
        if arxiv:
            return arxiv.group()
        name = Path(text).name
        return name[:-4] if name.lower().endswith('.pdf') else name
    visual = {document(p.get('document_id') or p.get('document') or Path(p['path']).parent.name) for p in row['candidate_pages']}
    text = [document(c.get('document_id') or c.get('document')) for c in row['policy_chunks']]
    matches = [d in visual for d in text]
    return [sum(matches) / len(text), len(set(text)) / len(text),
            len(visual) / len(row['candidate_pages']),
            next((i + 1 for i, match in enumerate(matches) if match), len(text) + 1) / len(text)]


def observed_features(row, answers, score, hidden, threshold):
    """Pure online-visible inputs; lazy providers reject unexecuted routes."""
    probs, rank = {}, {}
    for arm in ['joint', 'text']:
        probs[arm], rank[arm] = score(arm)
        probs[arm] = np.asarray(probs[arm])
    available = ['joint'] + (['text'] if answers['text'].strip() else [])
    choice = max(available, key=lambda a: (rank[a], -ARMS.index(a)))
    expanded = bool(probs[choice].min() < threshold)
    if expanded:
        probs['refined'], rank['refined'] = score('refined')
        probs['refined'] = np.asarray(probs['refined'])
        available = [a for a in ['joint', 'text', 'refined'] if answers[a].strip()] or ['joint']
        choice = max(available, key=lambda a: (rank[a], -ARMS.index(a)))
    h = np.asarray(hidden(choice))
    projection = np.random.default_rng(324).standard_normal((h.size, 16)) / np.sqrt(h.size)
    x = np.r_[h @ projection, probs[choice], rank[choice],
              [float(choice == a) for a in ['joint', 'text', 'refined']], float(expanded),
              probs['joint'], probs['text'],
              np.log1p([len(answers[a]) for a in ['joint', 'text', choice]]),
              float(answers['joint'] == answers['text']),
              float(expanded and answers['refined'] == answers['joint']),
              float(expanded and answers['refined'] == answers['text']),
              float(expanded and not answers['refined'].strip()), provenance(row)]
    assert x.shape == (41,) and np.isfinite(x).all()
    return choice, expanded, x


def observe(f):
    mapping = json.loads((HERE / 'teacher/PRIMARY_MAP.json').read_text())
    out = []
    for r in read(HERE / 'INPUTS.jsonl'):
        stem = hashlib.sha256(r['id'].encode()).hexdigest()
        p = HERE / 'features' / f / (stem + '.json')
        v = json.loads(p.read_text())
        assert sha(p.with_suffix('.npz')) == v['feature_sha256']
        actor = json.loads((HERE / 'records' / f / (stem + '.json')).read_text())
        assert sha(HERE / 'records' / f / (stem + '.json')) == v['actor_record_sha256']
        arrays = np.load(p.with_suffix('.npz'))['adapted']
        def source_score(arm):
            index = v['arm_indices'][arm]
            return v['probabilities'][index], v['ranking'][index]
        def source_hidden(arm):
            return arrays[v['arm_indices'][arm]]
        choice, expanded, x = observed_features(r, actor['answers'], source_score, source_hidden, v['config']['threshold'])
        quality = {}
        for a in ARMS:
            uid = mapping[f + '::' + a + '::' + r['id']]
            label = json.loads((HERE / 'teacher/primary' / (uid + '.json')).read_text())['judge']
            assert all(type(label[k]) is bool for k in KEYS)
            quality[a] = np.array([int(label[k]) for k in KEYS])
        stages = actor['stages']
        work = {k: float(v['generation_gpu_seconds']) for k, v in stages.items()}
        plan = sum(work[k] for k in ['search', 'locate', 'ground'])
        extra = [work['fusion_visual'], sum(work[k] for k in ['fusion_visual', 'fusion_text', 'fusion']),
                 work['direct'] + work['dr_visual'] + (0. if expanded else plan),
                 work['direct'] + work['text_ground'] + work['dr_visual_text'] + (0. if expanded else plan)]
        out.append(dict(id=r['id'], split=r['split'], group=r['source_group_id'], x=x,
                        quality=quality, incumbent=choice, expanded=expanded, extra=extra,
                        valid={a: bool(actor['answers'][a].strip()) for a in ARMS},
                        work=work, base=quality[choice]))
    return out


def main():
    results = {}
    for f in FAMILIES:
        rows = observe(f)
        train = np.array([r['split'] == 'fit' for r in rows])
        cal = ~train
        assert train.sum() == 234 and cal.sum() == 134
        x = np.array([r['x'] for r in rows], dtype=np.float64)
        mean, std = x[train].mean(0), x[train].std(0).clip(1e-5)
        z = np.c_[(x - mean) / std, np.ones(len(x))]
        base = np.array([r['base'] for r in rows])
        targets = np.array([[(r['quality'][a] if r['valid'][a] else r['base']) - r['base'] for a in OPTIONS] for r in rows])
        # Fixed alpha and projection for every family; no hyperparameter search.
        reg = np.eye(z.shape[1]) * 10.
        reg[-1, -1] = 0.
        weights = np.linalg.solve(z[train].T @ z[train] + reg,
                                  z[train].T @ targets[train].reshape(train.sum(), -1))
        predicted = (z @ weights).reshape(len(rows), len(OPTIONS), 3)
        # Costs are estimated from FIT stage means, never future answer lengths.
        fit_mean = {k: np.mean([r['work'][k] for r in rows if r['split'] == 'fit']) for k in rows[0]['work']}
        plan = sum(fit_mean[k] for k in ['search', 'locate', 'ground'])
        costs = np.array([[fit_mean['fusion_visual'], sum(fit_mean[k] for k in ['fusion_visual', 'fusion_text', 'fusion']),
                           fit_mean['direct'] + fit_mean['dr_visual'] + (0. if r['expanded'] else plan),
                           fit_mean['direct'] + fit_mean['text_ground'] + fit_mean['dr_visual_text'] + (0. if r['expanded'] else plan)] for r in rows])
        generation_base_proxy = np.array([fit_mean['joint'] + fit_mean['text'] +
                (plan + fit_mean['refined'] if r['expanded'] else 0.) for r in rows])
        fusion_proxy = sum(fit_mean[k] for k in ['fusion_visual', 'fusion_text', 'fusion'])
        cost_unit = costs[train].mean()
        costs /= cost_unit
        gains = predicted.mean(2)
        # Fixed shared penalty grid. Calibration includes actual harms, not an oracle.
        profiles = []
        target_strict = max(sum(r['quality'][a][0] for r in rows if r['split'] == 'cal') for a in ARMS)
        target_avg_count = max(sum(r['quality'][a].sum() for r in rows if r['split'] == 'cal') for a in ARMS)
        for penalty in [0., .01, .025, .05, .1, .2, .4, .8, 1.6, 10., float('inf')]:
            utility = np.c_[np.zeros(len(rows)), gains - penalty * costs]
            action = utility.argmax(1)
            value = base.copy()
            for i, a in enumerate(action):
                if a and rows[i]['valid'][OPTIONS[a - 1]]:
                    value[i] = rows[i]['quality'][OPTIONS[a - 1]]
            count = value[cal].sum(0)
            extra_proxy = np.where(action > 0, costs[np.arange(len(rows)), np.maximum(action - 1, 0)] * cost_unit, 0.)
            budget_proxy = bool(np.sum(generation_base_proxy[cal] + extra_proxy[cal]) <= fusion_proxy * cal.sum())
            eligible = bool(np.all(count >= base[cal].sum(0)) and count[0] >= target_strict
                            and count.sum() > target_avg_count and budget_proxy)
            profiles.append(dict(penalty=None if not np.isfinite(penalty) else penalty,
                    counts=count.tolist(), actions=np.bincount(action[cal], minlength=len(OPTIONS) + 1).tolist(),
                    preserve_scope_every_metric=bool(np.all(count >= base[cal].sum(0))),
                    reaches_best_fixed_strict_and_avg=eligible,
                    strict_avg_gain_over_best_fixed=bool(count.sum() > target_avg_count),
                    generation_only_budget_screen=budget_proxy,
                    budget_screen_excludes_verifier_and_is_not_actual_serving_cost=True,
                    predicted_total_generation_seconds=float(np.sum(generation_base_proxy[cal] + extra_proxy[cal])),
                    fixed_fusion_generation_seconds=float(fusion_proxy * cal.sum()),
                    predicted_extra_cost_proxy=float(np.sum(np.where(action[cal] > 0, costs[cal, np.maximum(action[cal] - 1, 0)], 0.)))))
        eligible = [r for r in profiles if r['reaches_best_fixed_strict_and_avg']]
        chosen = max(eligible, key=lambda r: (sum(r['counts']), -r['predicted_extra_cost_proxy'])) if eligible else None
        folder = HERE / 'forecaster' / f
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / 'gain_head.npz', mean=mean, std=std, weights=weights)
        results[f] = dict(n_fit=234, n_cal=134, alpha=10., projection_dimension=16,
                         incumbent_cal_counts=base[cal].sum(0).tolist(),
                         fixed_cal_counts={a: np.sum([r['quality'][a] for r in rows if r['split'] == 'cal'], axis=0).tolist() for a in ARMS},
                         profiles=profiles, selected=chosen,
                         status='promising_requires_fresh_confirmation_and_actual_cost' if chosen else 'no_promotion_keep_frozen_reference')
    atomic(HERE / 'DEVELOPMENT_RESULTS.json', dict(models=results, benchmark_records_never_loaded=True,
             no_future_candidate_inputs=True, offline_teacher_only=True, signed_realized_metric_gain_not_oracle=True,
             calibration_is_development_not_fresh_test=True, no_verified_cost_or_quality_win=True,
             all_three_promising=all(v['selected'] is not None for v in results.values())))


if __name__ == '__main__':
    main()
