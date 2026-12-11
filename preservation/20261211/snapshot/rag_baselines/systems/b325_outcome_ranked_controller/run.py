"""Primary-outcome calibration of cached source states; development only.

No new QA calls, no benchmark rows, no future-answer gate inputs. FIT gate
examples use target-source-group cross-fitted primary scores. CAL and eventual
inference use the primary head fitted on all FIT examples.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import systems.b324_clean_global_options.postfit as parent

ROOT = parent.ROOT
HERE = ROOT / 'experiments/b325_outcome_ranked_controller'
SOURCE = ROOT / 'experiments/b324_clean_global_options'


def point_features(row, arm, hidden, probabilities, source_rank, text):
    hidden = np.asarray(hidden)
    projection = np.random.default_rng(324).standard_normal((hidden.size, 16)) / np.sqrt(hidden.size)
    value = np.r_[hidden @ projection, probabilities, source_rank,
                  np.log1p(len(text)), [float(arm == a) for a in parent.ARMS],
                  parent.provenance(row)]
    assert value.shape == (33,) and np.isfinite(value).all()
    return value


def fit_head(x, y):
    mean, std = x.mean(0), x.std(0).clip(1e-5)
    z = np.c_[(x - mean) / std, np.ones(len(x))]
    regularizer = np.eye(z.shape[1]) * 10.
    regularizer[-1, -1] = 0.
    weights = np.linalg.solve(z.T @ z + regularizer, z.T @ y)
    return mean, std, weights


def predict(head, x):
    mean, std, weights = head
    return np.c_[(x - mean) / std, np.ones(len(x))] @ weights


def prepare():
    assert not (HERE / 'PROTOCOL.json').exists(), 'Never silently overwrite a development recipe.'
    HERE.mkdir(parents=True, exist_ok=True)
    assert json.loads((SOURCE / 'STATE.json').read_text())['phase'] == 'development_complete_requires_review'
    for name in ['INPUTS.jsonl', 'records', 'features', 'teacher']:
        (HERE / name).symlink_to(SOURCE / name, target_is_directory=(SOURCE / name).is_dir())
    parent.atomic(HERE / 'PROTOCOL.json', dict(
        unix=time.time(), parent=str(SOURCE), development_iteration=True,
        reason='Source-support ranking is not directly calibrated to primary answer correctness. Fit primary-outcome readouts before using those observed states to forecast additional computation.',
        actual_QA_outputs_and_primary_labels_unchanged=True,
        no_new_model_generation_or_online_teacher=True,
        frozen_source_adapter_and_absolute_adequacy_head=True,
        point_features=33, random_projection_dimension=16, random_seed=324,
        point_targets='Actual correct/factual/complete flags, all8 actual FIT arms, not oracle labels.',
        point_ridge_alpha=10., ranking='Mean of three raw primary-outcome readouts; no probability claim or clipping.',
        gate_training='Five target-source-group cross-fitted primary rankings for FIT. Final all-FIT primary readout for CAL/inference.',
        fold='sha256(325-primary-crossfit::source_group_id) mod5; fixed before this experiment CAL outcomes.',
        fold_limit='Target sources are grouped; supplied distractor contexts can be shared within FIT folds. Full FIT/CAL supplied source separation follows parent audit.',
        runtime='Readouts use already-paid source hidden states and supplied metadata. Rank only executed J/T, then R only if actually requested. Unexecuted fallback answers are targets only.',
        downstream='Exactly parent41-feature signed-gain ridge, penalty grid and cost screen. Preserve every metric of BOTH original SCOPE and the new outcome-ranked incumbent; no relaxed one-answer tolerance.',
        no_benchmark_labels_inputs_or_outcomes_loaded=True,
        fresh_confirmation_not_consumed=True,
        not_yet_a_verified_quality_or_cost_win=True,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def run():
    protocol = json.loads((HERE / 'PROTOCOL.json').read_text())
    assert protocol['code_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    parent.HERE = HERE
    old_observe = parent.observe

    def calibrated_observe(family):
        observations = old_observe(family)
        inputs = parent.read(HERE / 'INPUTS.jsonl')
        features, actors, states = [], [], []
        point_x, point_y = [], []
        for row, observed in zip(inputs, observations):
            assert row['id'] == observed['id']
            stem = hashlib.sha256(row['id'].encode()).hexdigest()
            actor = json.loads((HERE / 'records' / family / (stem + '.json')).read_text())
            feat_path = HERE / 'features' / family / (stem + '.json')
            feat = json.loads(feat_path.read_text())
            arrays = np.load(feat_path.with_suffix('.npz'))['adapted']
            features.append(feat)
            actors.append(actor)
            states.append(arrays)
            point_x.append([point_features(row, arm, arrays[feat['arm_indices'][arm]],
                feat['probabilities'][feat['arm_indices'][arm]],
                feat['ranking'][feat['arm_indices'][arm]], actor['answers'][arm])
                for arm in parent.ARMS])
            point_y.append([observed['quality'][arm] for arm in parent.ARMS])
        point_x, point_y = np.asarray(point_x), np.asarray(point_y)
        fit = np.array([r['split'] == 'fit' for r in observations])
        fold = np.array([int(hashlib.sha256(('325-primary-crossfit::' + r['group']).encode()).hexdigest(), 16) % 5 for r in observations])
        estimated = np.full(point_y.shape, np.nan)
        fold_audit = []
        for index in range(5):
            train, held = fit & (fold != index), fit & (fold == index)
            assert train.any() and held.any()
            assert not {r['group'] for r, use in zip(observations, train) if use} & {r['group'] for r, use in zip(observations, held) if use}
            head = fit_head(point_x[train].reshape(-1, 33), point_y[train].reshape(-1, 3))
            estimated[held] = predict(head, point_x[held].reshape(-1, 33)).reshape(-1, 8, 3)
            fold_audit.append(dict(fold=index, train_questions=int(train.sum()), held_questions=int(held.sum())))
        head = fit_head(point_x[fit].reshape(-1, 33), point_y[fit].reshape(-1, 3))
        estimated[~fit] = predict(head, point_x[~fit].reshape(-1, 33)).reshape(-1, 8, 3)
        assert np.isfinite(estimated).all()
        folder = HERE / 'primary_heads' / family
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / 'primary_head.npz', mean=head[0], std=head[1], weights=head[2])
        parent.atomic(folder / 'AUDIT.json', dict(folds=fold_audit, fit_questions=int(fit.sum()),
            calibration_questions=int((~fit).sum()), calibration_labels_used_for_point_training=False,
            crossfit_targets_only=True, primary_coefficients=int(head[2].size)))
        for i, (row, observed) in enumerate(zip(inputs, observations)):
            feat, actor, arrays = features[i], actors[i], states[i]
            def score(arm):
                return feat['probabilities'][feat['arm_indices'][arm]], float(estimated[i, parent.ARMS.index(arm)].mean())
            def hidden(arm):
                return arrays[feat['arm_indices'][arm]]
            choice, expanded, x = parent.observed_features(row, actor['answers'], score, hidden, feat['config']['threshold'])
            work = observed['work']
            plan = sum(work[k] for k in ['search', 'locate', 'ground'])
            observed.update(incumbent=choice, expanded=expanded, x=x, base=observed['quality'][choice],
                extra=[work['fusion_visual'], sum(work[k] for k in ['fusion_visual', 'fusion_text', 'fusion']),
                       work['direct'] + work['dr_visual'] + (0. if expanded else plan),
                       work['direct'] + work['text_ground'] + work['dr_visual_text'] + (0. if expanded else plan)])
        return observations

    parent.observe = calibrated_observe
    parent.main()
    # Ranking must not weaken the retention requirement against old SCOPE.
    results = json.loads((HERE / 'DEVELOPMENT_RESULTS.json').read_text())
    old_results = json.loads((SOURCE / 'DEVELOPMENT_RESULTS.json').read_text())
    for family, result in results['models'].items():
        floor = old_results['models'][family]['incumbent_cal_counts']
        result['original_scope_cal_counts'] = floor
        for profile in result['profiles']:
            profile['preserve_original_scope_every_metric'] = bool(np.all(np.array(profile['counts']) >= floor))
            profile['reaches_best_fixed_strict_and_avg'] &= profile['preserve_original_scope_every_metric']
        eligible = [p for p in result['profiles'] if p['reaches_best_fixed_strict_and_avg']]
        result['selected'] = max(eligible, key=lambda p: (sum(p['counts']), -p['predicted_extra_cost_proxy'])) if eligible else None
        result['status'] = 'promising_requires_fresh_confirmation_and_actual_cost' if eligible else 'no_promotion_keep_frozen_reference'
    results['all_three_promising'] = all(v['selected'] is not None for v in results['models'].values())
    results['source_ranking_calibrated_to_primary_outcomes'] = True
    results['FIT_rankings_are_target_source_group_crossfitted'] = True
    results['original_scope_retention_floor_never_relaxed'] = True
    parent.atomic(HERE / 'DEVELOPMENT_RESULTS.json', results)


if __name__ == '__main__':
    import sys
    prepare() if sys.argv[1:] == ['prepare'] else run()
