"""FIT-only readouts and tree splits; CAL-only threshold/policy selection."""
import argparse
import json
import time
from systems.b339_complete_model_suite.common import *


def main(family):
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression, Ridge
    from systems.b339_complete_model_suite.teacher import training_rows, primary_key
    from systems.b324_clean_global_options.postfit import observed_features
    from systems.b327_full_information_policy.run import tree_fit, tree_predict, PRICES
    rows = training_rows(family)
    train = np.array([r['split'] == 'fit' for r in rows])
    cal = ~train
    assert train.sum() == 234 and cal.sum() == 134
    arms = ['joint', 'text', 'refined', 'fusion']
    metadata, features, primary, actors = [], {}, [], []
    for row in rows:
        meta = json.loads((HERE / 'features' / family / stem(row)).read_text())
        assert meta['feature_sha256'] == sha(HERE / 'features' / family / Path(stem(row)).with_suffix('.npz'))
        metadata.append(meta)
        actor = json.loads((HERE / 'dev' / family / stem(row)).read_text())
        actors.append(actor)
        primary.append({a: [int(json.loads((HERE / 'development_teacher' / family / 'primary' /
            (primary_key(row, actor['answers'][a]) + '.json')).read_text())['judge'][k]) for k in KEYS] for a in ARMS})
    fit_indices = np.where(train)[0]
    folder = HERE / 'training' / family
    profiles = {}
    for feature in ['adapted', 'frozen']:
        h = []
        sx, sy, sw, dx, dy, dw = [], [], [], [], [], []
        pair_contexts = 0
        for i, row in enumerate(rows):
            z = np.load(HERE / 'features' / family / Path(stem(row)).with_suffix('.npz'))[feature]
            values = np.array([z[metadata[i]['arm_indices'][arm]] for arm in arms], dtype=np.float64)
            h.append(values)
            if not train[i]:
                continue
            enabled = [j for j, arm in enumerate(arms) if row['supervision_enabled'][arm]]
            for j in enabled:
                sx.append(values[j]); sy.append(row['quality'][arms[j]]); sw.append(1/len(enabled))
            pairs = [(j, k) for j in enabled for k in enabled if j != k]
            pair_contexts += bool(pairs)
            for j, k in pairs:
                dx.append(values[j]-values[k])
                dy.append(np.array(row['quality'][arms[j]])-row['quality'][arms[k]])
                dw.append(1/len(pairs))
        h = np.asarray(h)
        features[feature] = h
        x, y = np.asarray(sx), np.asarray(sy)
        center = x.mean(0)
        scale = float(np.sqrt(np.mean((x-center)**2)))
        assert scale > 0 and len(dx) >= 100
        weights = np.array(sw); weights *= len(weights)/weights.sum()
        w, b = [], []
        for k in range(3):
            assert len(np.unique(y[:, k])) == 2
            lr = LogisticRegression(C=1, solver='lbfgs', max_iter=2000, tol=1e-8, random_state=297)
            lr.fit((x-center)/scale, y[:, k], sample_weight=weights)
            assert lr.n_iter_[0] < 2000
            coef = lr.coef_[0]/scale
            w.append(coef); b.append(float(lr.intercept_[0]-coef@center))
        w, b = np.asarray(w), np.asarray(b)
        absolute = dict(weight=torch.tensor(w, dtype=torch.float64), bias=torch.tensor(b, dtype=torch.float64))
        torch.save(absolute, folder / (feature + '_source_head.pt'))
        dx, dy = np.asarray(dx), np.asarray(dy)
        ds = float(np.sqrt(np.mean(np.sum(dx*dx, 1))))
        assert ds > 0
        weights = np.asarray(dw); weights *= pair_contexts/weights.sum()
        ridge = Ridge(alpha=1, fit_intercept=False, solver='cholesky')
        ridge.fit(dx/ds, dy, sample_weight=weights)
        rw = ridge.coef_/ds
        torch.save(dict(weight=torch.tensor(rw, dtype=torch.float64), bias=torch.zeros(3, dtype=torch.float64)),
            folder / (feature + '_rank_head.pt'))
        probabilities = 1/(1+np.exp(-np.clip(h@w.T+b, -50, 50)))
        rank = (h@rw.T).mean(2)
        selection_rank = rank.copy()
        for i, actor in enumerate(actors):
            for j, arm in enumerate(arms):
                if not actor['answers'][arm].strip():
                    selection_rank[i, j] = -1e100
        labels = np.asarray([[primary[i][arm] for arm in arms] for i in range(len(rows))])
        selected = selection_rank.argmax(1)
        counts = labels[np.arange(len(rows)), selected][cal].sum(0)
        profiles[feature] = dict(counts=counts.tolist(), probabilities=probabilities, ranks=rank,
            source_proposals=len(sx), ranking_pairs=len(dx))
    selected_feature = max(profiles, key=lambda f: (sum(profiles[f]['counts']), profiles[f]['counts'][0], f))
    selected = profiles[selected_feature]
    probs, ranks = selected['probabilities'], selected['ranks']
    h = features[selected_feature]
    labels = np.asarray([[primary[i][a] for a in arms] for i in range(len(rows))])
    initial = []
    for i, actor in enumerate(actors):
        available = [0] + ([1] if actor['answers']['text'].strip() else [])
        initial.append(max(available, key=lambda k: (ranks[i, k], -k)))
    initial = np.array(initial)
    gap = probs[np.arange(len(rows)), initial].min(1)
    thresholds = sorted(set([0., float(gap[cal].max()+1)] + [float(np.nextafter(v, np.inf)) for v in gap[cal]]))
    work = {k: float(np.mean([a['stages'][k]['wall_seconds'] for a, use in zip(actors, train) if use])) for k in actors[0]['stages']}
    plan = sum(work[k] for k in ['search', 'locate', 'ground'])
    reference_cost = work['joint'] + plan + work['refined']
    fixed_best = max(labels[cal].sum(0).sum(1))
    threshold_profiles = []
    for threshold in thresholds:
        expanded = gap < threshold
        later = np.array([max([j for j in range(3) if actors[i]['answers'][arms[j]].strip()] or [0],
            key=lambda j: (ranks[i, j], -j)) for i in range(len(rows))])
        route = np.where(expanded, later, initial)
        count = labels[np.arange(len(rows)), route][cal].sum(0)
        cost = work['joint'] + work['text'] + expanded*(plan+work['refined'])
        eligible = bool(count.sum() >= fixed_best and cost[cal].sum() <= reference_cost*cal.sum())
        threshold_profiles.append(dict(threshold=threshold, counts=count.tolist(), eligible=eligible,
            generation_time_proxy=float(cost[cal].sum())))
    allowed = [p for p in threshold_profiles if p['eligible']]
    chosen = max(allowed, key=lambda p: (sum(p['counts']), -p['generation_time_proxy'])) if allowed else threshold_profiles[0]
    threshold = chosen['threshold']
    config = dict(family=family, feature=selected_feature, threshold=threshold,
        adapter=str(folder/'adapter'), adapter_sha256=sha(folder/'adapter/adapter_model.safetensors'),
        absolute_head=str(folder/(selected_feature+'_source_head.pt')),
        absolute_sha256=sha(folder/(selected_feature+'_source_head.pt')),
        ranking_head=str(folder/(selected_feature+'_rank_head.pt')),
        ranking_sha256=sha(folder/(selected_feature+'_rank_head.pt')),
        no_online_teacher=True, calibrated_only_on_public_development=True,
        threshold_promotion_passed=bool(allowed), no_eligible_threshold_means_rank_J_T_without_refinement=not bool(allowed))
    atomic(config_path(family), config)
    atomic(folder/'READOUT_CALIBRATION.json', dict(selected_feature=selected_feature,
        feature_profiles={f: {k: v for k, v in p.items() if k not in ['probabilities', 'ranks']} for f, p in profiles.items()},
        threshold_profiles=threshold_profiles, selected_threshold=chosen,
        fixed_source_readout_C=1, fixed_rank_alpha=1, no_benchmark_inputs=True))
    observations = []
    for i, row in enumerate(rows):
        def score(arm):
            j = arms.index(arm)
            return probs[i, j], ranks[i, j]
        choice, expanded, x = observed_features(row, actors[i]['answers'], score,
            lambda arm: h[i, arms.index(arm)], threshold)
        observations.append(dict(id=row['id'], group=row['source_group_id'], split=row['split'],
            x=x, expanded=expanded, base=np.array(primary[i][choice]),
            quality=primary[i], valid={a: bool(actors[i]['answers'][a].strip()) for a in ARMS}))
    x = np.array([r['x'] for r in observations])
    base = np.array([r['base'] for r in observations])
    optional = ['visual_expert', 'fusion', 'dr_visual', 'dr_visual_text']
    outcome = np.array([[(r['quality'][arm] if r['valid'][arm] else r['base']) for arm in optional] for r in observations])
    gains = np.c_[np.zeros(len(rows)), (outcome-base[:, None, :]).mean(2)]
    costs = np.array([[0., work['fusion_visual'], work['fusion_visual']+work['fusion_text']+work['fusion'],
        work['direct']+work['dr_visual']+(0. if r['expanded'] else plan),
        work['direct']+work['text_ground']+work['dr_visual_text']+(0. if r['expanded'] else plan)] for r in observations])
    unit = costs[train, 1:].mean()
    root_work = np.array([work['joint']+work['text']+(plan+work['refined'] if r['expanded'] else 0.) for r in observations])
    fusion_work = work['fusion_visual']+work['fusion_text']+work['fusion']
    fold = np.array([int(hashlib.sha256(('327-policy-fold::'+r['group']).encode()).hexdigest(), 16)%5 for r in observations])
    fixed_counts = {a: np.sum([primary[i][a] for i in np.where(cal)[0]], 0).tolist() for a in ARMS}
    strict_floor = max(c[0] for c in fixed_counts.values())
    average_floor = max(sum(c) for c in fixed_counts.values())
    trees, tree_profiles = [], []
    for price in PRICES:
        cv = []
        if not np.isfinite(price):
            depth, tree = 0, dict(action=0, count=int(train.sum()))
        else:
            utility = gains-price*costs/unit
            for depth in range(4):
                actions = np.full(len(rows), -1, dtype=int)
                for index in range(5):
                    fit_mask, held = train & (fold != index), train & (fold == index)
                    tree = tree_fit(x[fit_mask], utility[fit_mask], depth)
                    actions[held] = tree_predict(tree, x[held])
                assert (actions[train] >= 0).all()
                cv.append(float(utility[np.where(train)[0], actions[train]].mean()))
            depth = max(range(4), key=lambda d: (cv[d], -d))
            tree = tree_fit(x[train], utility[train], depth)
        action = tree_predict(tree, x)
        value = base.copy()
        called = action > 0
        value[called] = outcome[np.where(called)[0], action[called]-1]
        count = value[cal].sum(0)
        proxy = root_work+costs[np.arange(len(rows)), action]
        eligible = bool(np.all(count >= base[cal].sum(0)) and count[0] >= strict_floor
            and count.sum() > average_floor and proxy[cal].sum() < fusion_work*cal.sum())
        trees.append(tree)
        tree_profiles.append(dict(price=float(price) if np.isfinite(price) else None, depth=depth,
            FIT_grouped_cv_utilities=cv, counts=count.tolist(), eligible=eligible,
            predicted_total_generation_work=float(proxy[cal].sum()),
            actions=np.bincount(action[cal], minlength=5).tolist()))
    eligible = [i for i, p in enumerate(tree_profiles) if p['eligible']]
    chosen_index = max(eligible, key=lambda i: (sum(tree_profiles[i]['counts']), -tree_profiles[i]['predicted_total_generation_work'])) if eligible else None
    tree = trees[chosen_index] if chosen_index is not None else dict(action=0, count=234)
    atomic(policy_path(family), dict(tree=tree, selected_index=chosen_index,
        promoted_new_branch=chosen_index is not None, actions=['keep', 'visual_expert', 'fusion', 'dr_v', 'dr_vt'],
        profiles=tree_profiles, candidate_trees=trees, constant_check_refine_if_no_eligible_policy=chosen_index is None))
    atomic(HERE/'frozen'/(family+'_FROZEN.json'), dict(complete=True,
        config_sha256=sha(config_path(family)), policy_sha256=sha(policy_path(family)),
        no_benchmark_inputs_or_outcomes_fitted=True, cost_proxy_excludes_checker_overhead=True,
        estimated_cost_unit='FIT generation HTTP wall time; not CUDA busy time', unix=time.time()))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--family', required=True)
    main(p.parse_args().family)
