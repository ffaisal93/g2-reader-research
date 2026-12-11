"""Learn actual optional-route gains from the exact visual-reader prefix."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from systems.b326_faithful_prefix_controller.features import HERE, SOURCE, ROOT, FAMILIES
from systems.b323_drvt_completion.run import read, atomic, sha
import systems.b324_clean_global_options.postfit as old

OPTIONS = ['fusion', 'scope', 'dr_visual', 'dr_visual_text']


def prepare():
    assert not (HERE / 'PROTOCOL.json').exists()
    HERE.mkdir(parents=True, exist_ok=True)
    assert (SOURCE / 'DEVELOPMENT_RESULTS.json').exists()
    for folder in ['frontier', 'logs', 'controls', 'features']:
        (HERE / folder).mkdir(exist_ok=True)
    paths = list((ROOT / 'systems/b326_faithful_prefix_controller').glob('*.py'))
    paths += list((HERE / 'frontier').glob('*'))
    atomic(HERE / 'PROTOCOL.json', dict(
        unix=time.time(), development_iteration=True, fit=234, cal=134,
        source=str(SOURCE), input_sha256=sha(SOURCE / 'INPUTS.jsonl'),
        code_sha256={str(p.relative_to(ROOT)): sha(p) for p in paths if p.is_file()},
        root='Exact fixed VisDoM structured visual reader512; same base model, five provided images and prompt.',
        choices=['return parsed visual answer'] + OPTIONS,
        fallback_fidelity='Fusion reuses that exact visual-reader response. SCOPE/DR-V/DR-VT are unchanged fixed algorithms, executed only if requested. Actual empty fallback outputs remain failures; no hidden answer repair.',
        empty_root='Skip source verification and use unchanged fusion; the missing explicit Answer is never inferred from reasoning.',
        source_features='Frozen source critic on visual-only root prefix; existing cached-prefix snapshot is the intended runtime. Offline extraction replays prefill and is not a speed claim.',
        features=27, projection=16, seed=324, ridge_alpha=10.,
        targets='Signed actual strict/factual/complete fallback-minus-root outcomes on FIT; no oracle selector. Only observed root state/length/source scores and supplied retrieval metadata are gate inputs.',
        no_future_candidate_states_answers_lengths_or_routes_in_gate_inputs=True,
        scope_target='Original frozen SCOPE answer/labels, reconstructed from existing actual J/T/R and their frozen source checks. Only a counterfactual target; never an early gate feature.',
        cost='FIT means only; no CAL future timing. Fusion pays T+fusion because root V is already paid. Other routes pay full unchanged work. Conservatively charge full source-prefill replay plus measured critic queries, although runtime intends prefix reuse.',
        scope_cost='FIT unconditional mean of SCOPE generation plus FIT replay-prefill and all3 source queries; never CAL per-question future expansion decisions.',
        prices=[0., .01, .025, .05, .1, .2, .4, .8, 1.6, 10., 'infinity'],
        eligibility='Preserve all3 original SCOPE and root metrics; match strongest fixed strict and strictly exceed strongest fixed Avg3; cost proxy below fixed fusion. Fresh quality confirmation and paired actual serving cost still required.',
        no_QA_or_verifier_weight_changes=True, no_online_teacher=True,
        no_benchmark_records_or_outcomes_for_fitting=True,
        calibration_is_reused_development_not_fresh_confirmation=True,
        control='Explicit always-fusion compiles away the gate/verification and reproduces fixed visual/text/fusion outputs; benchmark against the actual parallel fixed route, not an artificially sequential control.',
        timing_limit='A conditional prefix can lose V/T overlap; measure latency and charged speculative/cancelled work, not just calls or stage sums.',
        no_verified_cost_or_quality_win=True))
    atomic(HERE / 'STATE.json', dict(phase='source_feature_collection', jobs=[], counts={f: 0 for f in FAMILIES}))


def observe(family):
    # Old source checks supply a realized SCOPE target, not an online input.
    old.HERE = SOURCE
    scope = old.observe(family)
    rows = read(SOURCE / 'INPUTS.jsonl')
    out = []
    for row, prior in zip(rows, scope):
        assert row['id'] == prior['id']
        stem = hashlib.sha256(row['id'].encode()).hexdigest()
        actor_path = SOURCE / 'records' / family / (stem + '.json')
        actor = json.loads(actor_path.read_text())
        path = HERE / 'features' / family / (stem + '.json')
        feat = json.loads(path.read_text())
        assert sha(actor_path) == feat['actor_sha256']
        answer = actor['answers']['visual_expert']
        assert hashlib.sha256(answer.encode()).hexdigest() == feat['root_answer_sha256']
        if answer.strip():
            assert sha(path.with_suffix('.npz')) == feat['feature_sha256']
            hidden = np.load(path.with_suffix('.npz'))['adapted'].reshape(-1)
            projection = np.random.default_rng(324).standard_normal((hidden.size, 16)) / np.sqrt(hidden.size)
            visual = actor['stages']['fusion_visual']
            x = np.r_[hidden @ projection, feat['source']['probabilities'], feat['source']['ranking'],
                      np.log1p(len(answer)), visual['output_tokens'] / visual['max_tokens'],
                      float(visual['output_tokens'] >= visual['max_tokens']), old.provenance(row)]
        else:
            x = np.zeros(27)  # No readout is evaluated for the forced fusion case.
        assert x.shape == (27,) and np.isfinite(x).all()
        qualities = [prior['quality']['fusion'], prior['base'],
                     prior['quality']['dr_visual'], prior['quality']['dr_visual_text']]
        out.append(dict(id=row['id'], split=row['split'], group=prior['group'], x=x,
            empty=not bool(answer.strip()), base=prior['quality']['visual_expert'],
            quality=np.array(qualities), work=prior['work'], scope_expanded=prior['expanded'],
            all_fixed=prior['quality'], source=feat))
    return out


def main():
    protocol = json.loads((HERE / 'PROTOCOL.json').read_text())
    for path, fingerprint in protocol['code_sha256'].items():
        assert sha(ROOT / path) == fingerprint, path
    results = {}
    for family in FAMILIES:
        rows = observe(family)
        fit = np.array([r['split'] == 'fit' for r in rows])
        cal = ~fit
        empty = np.array([r['empty'] for r in rows])
        eligible_fit = fit & ~empty
        x = np.array([r['x'] for r in rows], dtype=np.float64)
        base = np.array([r['base'] for r in rows])
        quality = np.array([r['quality'] for r in rows])
        target = quality - base[:, None, :]
        mean, std = x[eligible_fit].mean(0), x[eligible_fit].std(0).clip(1e-5)
        z = np.c_[(x - mean) / std, np.ones(len(rows))]
        reg = np.eye(28) * 10.
        reg[-1, -1] = 0.
        weights = np.linalg.solve(z[eligible_fit].T @ z[eligible_fit] + reg,
                                  z[eligible_fit].T @ target[eligible_fit].reshape(eligible_fit.sum(), -1))
        gains = (z @ weights).reshape(len(rows), 4, 3).mean(2)
        fit_rows = [r for r in rows if r['split'] == 'fit']
        work = {k: np.mean([r['work'][k] for r in fit_rows]) for k in fit_rows[0]['work']}
        plan = sum(work[k] for k in ['search', 'locate', 'ground'])
        source_cost = np.mean([r['source']['prefill_replay']['generation_gpu_seconds'] +
            r['source']['source']['gpu_seconds'] for r in fit_rows if not r['empty']])
        scope_source_cost = np.mean([r['source']['scope_fit_cost_only']['prefill_replay']['generation_gpu_seconds'] +
            sum(v['gpu_seconds'] for v in r['source']['scope_fit_cost_only']['queries'].values()) for r in fit_rows])
        scope_generation = np.mean([r['work']['joint'] + r['work']['text'] +
            (sum(r['work'][k] for k in ['search', 'locate', 'ground', 'refined']) if r['scope_expanded'] else 0.) for r in fit_rows])
        extra = np.array([work['fusion_text'] + work['fusion'], scope_generation + scope_source_cost,
                          work['direct'] + plan + work['dr_visual'],
                          work['direct'] + plan + work['text_ground'] + work['dr_visual_text']])
        root_work = work['fusion_visual'] + (~empty).astype(float) * source_cost
        fixed_fusion = work['fusion_visual'] + work['fusion_text'] + work['fusion']
        scope_counts = quality[cal, 1].sum(0)
        root_counts = base[cal].sum(0)
        fixed_counts = {arm: np.sum([r['all_fixed'][arm] for r in rows if r['split'] == 'cal'], axis=0).tolist() for arm in old.ARMS}
        strongest_strict = max([c[0] for c in fixed_counts.values()] + [scope_counts[0]])
        strongest_sum = max([sum(c) for c in fixed_counts.values()] + [sum(scope_counts)])
        unit = extra.mean()
        profiles = []
        for price in [0., .01, .025, .05, .1, .2, .4, .8, 1.6, 10., float('inf')]:
            action = np.c_[np.zeros(len(rows)), gains - price * extra / unit].argmax(1)
            action[empty] = 1  # Deterministic validity fallback; no critic query.
            values = base.copy()
            called = action > 0
            values[called] = quality[np.where(called)[0], action[called] - 1]
            counts = values[cal].sum(0)
            costs = root_work + np.where(called, extra[np.maximum(action - 1, 0)], 0.)
            budget = bool(costs[cal].sum() < fixed_fusion * cal.sum())
            retention = bool(np.all(counts >= scope_counts) and np.all(counts >= root_counts))
            eligible = bool(retention and counts[0] >= strongest_strict and counts.sum() > strongest_sum and budget)
            profiles.append(dict(price=None if not np.isfinite(price) else price, counts=counts.tolist(),
                actions=np.bincount(action[cal], minlength=5).tolist(), preserve_scope_and_root_every_metric=retention,
                reaches_best_fixed_strict_and_exceeds_best_fixed_avg=bool(counts[0] >= strongest_strict and counts.sum() > strongest_sum),
                conservative_GPU_work_proxy_below_fusion=budget, eligible=eligible,
                predicted_total_gpu_work=float(costs[cal].sum()), fixed_fusion_gpu_work=float(fixed_fusion * cal.sum())))
        allowed = [p for p in profiles if p['eligible']]
        chosen = max(allowed, key=lambda p: (sum(p['counts']), -p['predicted_total_gpu_work'])) if allowed else None
        folder = HERE / 'gain_heads' / family
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / 'gain_head.npz', mean=mean, std=std, weights=weights)
        results[family] = dict(fit_questions=int(fit.sum()), usable_nonempty_fit=int(eligible_fit.sum()),
            calibration_questions=int(cal.sum()), root_cal_counts=root_counts.tolist(), scope_cal_counts=scope_counts.tolist(),
            fixed_cal_counts=fixed_counts, cost_estimates=dict(root_source_replay_and_query=source_cost,
                scope_source_replay_and_three_queries=scope_source_cost, optional_routes=extra.tolist()),
            profiles=profiles, selected=chosen,
            status='promising_requires_fresh_confirmation_and_actual_paired_timing' if chosen else 'no_promotion')
    atomic(HERE / 'DEVELOPMENT_RESULTS.json', dict(models=results,
        all_three_promising=all(r['selected'] is not None for r in results.values()),
        benchmark_records_never_loaded=True, QA_answers_and_labels_unchanged=True,
        no_future_candidate_gate_inputs=True, source_prefill_replay_conservatively_charged=True,
        not_an_actual_serving_cost_measurement=True, no_verified_cross_model_success=True))


if __name__ == '__main__':
    import sys
    prepare() if sys.argv[1:] == ['prepare'] else main()
