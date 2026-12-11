"""Tiny cost-sensitive policy trees from actual full-feedback training outcomes.

Same observed states/options/floors as B324. Train a decision rule directly,
rather than estimating every future answer's value with a linear regressor.
Tree depth is selected on target-source-group FIT folds, never CAL outcomes.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import systems.b324_clean_global_options.postfit as parent

SOURCE = parent.ROOT / 'experiments/b324_clean_global_options'
HERE = parent.ROOT / 'experiments/b327_full_information_policy'
PRICES = [0., .01, .025, .05, .1, .2, .4, .8, 1.6, 10., float('inf')]


def tree_fit(x, utility, depth, minimum=16):
    """Greedy full-information splits maximize realized leaf policy utility."""
    totals = utility.sum(0)
    action = int(totals.argmax())
    leaf = dict(action=action, count=len(x))
    if not depth or len(x) < 2 * minimum:
        return leaf
    best, split = float(totals[action]), None
    for feature in range(x.shape[1]):
        order = np.argsort(x[:, feature], kind='stable')
        values = x[order, feature]
        running = utility[order].cumsum(0)
        thresholds = np.unique(np.quantile(values, np.linspace(.1, .9, 9)))
        positions = np.unique(np.searchsorted(values, thresholds, side='right'))
        positions = positions[(positions >= minimum) & (positions <= len(x) - minimum)]
        for position in positions:
            if values[position - 1] == values[position]:
                continue
            left = running[position - 1]
            right = totals - left
            score = float(left.max() + right.max())
            if score > best + 1e-12:
                best = score
                split = feature, float((values[position - 1] + values[position]) / 2)
    if split is None:
        return leaf
    feature, threshold = split
    mask = x[:, feature] <= threshold
    assert mask.sum() >= minimum and (~mask).sum() >= minimum
    return dict(feature=feature, threshold=threshold, count=len(x),
                left=tree_fit(x[mask], utility[mask], depth - 1, minimum),
                right=tree_fit(x[~mask], utility[~mask], depth - 1, minimum))


def tree_predict(tree, x):
    out = []
    for row in x:
        node = tree
        while 'action' not in node:
            node = node['left'] if row[node['feature']] <= node['threshold'] else node['right']
        out.append(node['action'])
    return np.asarray(out, dtype=int)


def prepare():
    assert not (HERE / 'PROTOCOL.json').exists()
    HERE.mkdir(parents=True, exist_ok=True)
    parent.atomic(HERE / 'PROTOCOL.json', dict(unix=time.time(), source=str(SOURCE),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        development_iteration=True, no_new_QA_calls_or_online_teacher=True,
        root_options_features_and_floors='Exactly B324 original SCOPE with4 actual optional routes,41 observed-state features and134 source-held CAL questions. Original reference not overwritten.',
        training_objective='Direct sum of actual Avg3 outcome gains minus normalized measured-FIT expected cost; no imagined future-answer accuracy or oracle routing at inference.',
        tree='Greedy full-information policy tree; candidate depths0/1/2/3, minimum16 FIT questions per leaf,9 deterministic empirical-quantile thresholds per feature, ties prefer simpler/earlier action.',
        model_selection='For each fixed cost price, choose depth by five target-source-group FIT-fold realized policy utility. Then refit all234 FIT questions. No CAL labels select tree complexity.',
        fold='sha256(327-policy-fold::source_group_id) mod5; target groups held, supplied FIT distractors may overlap folds.',
        prices=['infinity' if not np.isfinite(p) else p for p in PRICES],
        calibration='Unchanged hard floors: preserve every original SCOPE metric, match strongest fixed strict and strictly exceed strongest fixed Avg3; cost screen below fusion. No one-answer tolerance.',
        runtime='At most3 feature comparisons; no extra decoder call. Actual verification and fallback work still must be timed.',
        cost_limit='Inherited generation-only FIT proxy excludes verifier overhead; not a real cost win.',
        no_benchmark_inputs_or_labels_loaded=True, fresh_confirmation_unconsumed=True,
        no_verified_cross_model_success=True))


def main():
    protocol = json.loads((HERE / 'PROTOCOL.json').read_text())
    assert protocol['code_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    parent.HERE = SOURCE
    results = {}
    for family in parent.FAMILIES:
        rows = parent.observe(family)
        fit = np.array([r['split'] == 'fit' for r in rows])
        cal = ~fit
        fold = np.array([int(hashlib.sha256(('327-policy-fold::' + r['group']).encode()).hexdigest(), 16) % 5 for r in rows])
        x = np.array([r['x'] for r in rows])
        base = np.array([r['base'] for r in rows])
        quality = np.array([[(r['quality'][arm] if r['valid'][arm] else r['base']) for arm in parent.OPTIONS] for r in rows])
        gains = np.c_[np.zeros(len(rows)), (quality - base[:, None, :]).mean(2)]
        work = {k: np.mean([r['work'][k] for r in rows if r['split'] == 'fit']) for k in rows[0]['work']}
        plan = sum(work[k] for k in ['search', 'locate', 'ground'])
        costs = np.array([[0., work['fusion_visual'], sum(work[k] for k in ['fusion_visual', 'fusion_text', 'fusion']),
            work['direct'] + work['dr_visual'] + (0. if r['expanded'] else plan),
            work['direct'] + work['text_ground'] + work['dr_visual_text'] + (0. if r['expanded'] else plan)] for r in rows])
        unit = costs[fit, 1:].mean()
        root_work = np.array([work['joint'] + work['text'] + (plan + work['refined'] if r['expanded'] else 0.) for r in rows])
        fusion_work = sum(work[k] for k in ['fusion_visual', 'fusion_text', 'fusion'])
        fixed_counts = {arm: np.sum([r['quality'][arm] for r in rows if r['split'] == 'cal'], axis=0).tolist() for arm in parent.ARMS}
        strict_floor = max(c[0] for c in fixed_counts.values())
        average_floor = max(sum(c) for c in fixed_counts.values())
        profiles, models = [], []
        for price in PRICES:
            if not np.isfinite(price):
                chosen_depth, model, cv = 0, dict(action=0, count=int(fit.sum())), []
            else:
                utility = gains - price * costs / unit
                cv = []
                for depth in range(4):
                    held_actions = np.full(len(rows), -1, dtype=int)
                    for index in range(5):
                        training, held = fit & (fold != index), fit & (fold == index)
                        assert not {r['group'] for r, use in zip(rows, training) if use} & {r['group'] for r, use in zip(rows, held) if use}
                        fitted = tree_fit(x[training], utility[training], depth)
                        held_actions[held] = tree_predict(fitted, x[held])
                    assert (held_actions[fit] >= 0).all()
                    cv.append(float(utility[np.where(fit)[0], held_actions[fit]].mean()))
                chosen_depth = max(range(4), key=lambda d: (cv[d], -d))
                model = tree_fit(x[fit], utility[fit], chosen_depth)
            action = tree_predict(model, x)
            values = base.copy()
            called = action > 0
            values[called] = quality[np.where(called)[0], action[called] - 1]
            counts = values[cal].sum(0)
            proxy = root_work + costs[np.arange(len(rows)), action]
            retained = bool(np.all(counts >= base[cal].sum(0)))
            budget = bool(proxy[cal].sum() < fusion_work * cal.sum())
            eligible = bool(retained and counts[0] >= strict_floor and counts.sum() > average_floor and budget)
            profiles.append(dict(price=None if not np.isfinite(price) else price, chosen_depth=chosen_depth,
                FIT_grouped_cv_utilities=cv, counts=counts.tolist(), actions=np.bincount(action[cal], minlength=5).tolist(),
                preserve_scope_every_metric=retained, eligible=eligible,
                reaches_best_fixed_strict_and_exceeds_avg=bool(counts[0] >= strict_floor and counts.sum() > average_floor),
                generation_only_work_proxy_below_fusion=budget,
                predicted_total_generation_work=float(proxy[cal].sum()), fixed_fusion_generation_work=float(fusion_work * cal.sum())))
            models.append(model)
        allowed = [i for i, profile in enumerate(profiles) if profile['eligible']]
        selected = max(allowed, key=lambda i: (sum(profiles[i]['counts']), -profiles[i]['predicted_total_generation_work'])) if allowed else None
        folder = HERE / 'policies'
        folder.mkdir(exist_ok=True)
        parent.atomic(folder / (family + '.json'), dict(options=['keep'] + parent.OPTIONS, trees=models,
            selected_index=selected, selected=profiles[selected] if selected is not None else None))
        results[family] = dict(incumbent_cal_counts=base[cal].sum(0).tolist(), fixed_cal_counts=fixed_counts,
            profiles=profiles, selected=profiles[selected] if selected is not None else None,
            status='promising_requires_fresh_confirmation_and_actual_cost' if selected is not None else 'no_promotion')
    parent.atomic(HERE / 'DEVELOPMENT_RESULTS.json', dict(models=results,
        all_three_promising=all(v['selected'] is not None for v in results.values()),
        same_recipe_for_every_checkpoint=True, model_complexity_selected_on_FIT_groups_only=True,
        no_future_candidate_gate_inputs=True, no_new_decoder_calls=True,
        no_benchmark_records_loaded=True, no_verified_quality_or_cost_win=True))


if __name__ == '__main__':
    import sys
    prepare() if sys.argv[1:] == ['prepare'] else main()
