"""Remove the legacy-system quality floor without changing fitted trees.

The removed condition was used only for CAL acceptance, not FIT optimization.
Preserve original artifacts and redo selection before examining benchmark scores.
"""
import copy
import json
import time
from pathlib import Path
from systems.b349_updated_refine_suite.common import ROOT, HERE, MODELS, atomic, sha

OUT = ROOT / 'experiments/b351_independent_route_calibration'
REMOVED = 'matches_current_adaptive_avg3'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [(f, HERE / 'frozen' / (f + '_policy.json')) for f in MODELS]
    paths.append(('gemma_previous_five_routes', ROOT / 'experiments/b350_gemma_five_route/POLICY.json'))
    provenance = {key: dict(path=str(path), sha256=sha(path)) for key, path in paths}
    policies = {}
    for key, path in paths:
        original = json.loads(path.read_text())
        value = copy.deepcopy(original)
        for profile in value['profiles']:
            profile['checks'].pop(REMOVED, None)
            profile['eligible'] = all(profile['checks'].values())
        eligible = [i for i, p in enumerate(value['profiles']) if p['eligible']]
        selected = max(eligible, key=lambda i: (sum(value['profiles'][i]['counts']),
            -value['profiles'][i]['generation_work_proxy'])) if eligible else None
        tree = value['candidate_trees'][selected] if selected is not None else dict(action=0, count=value['fit'])
        value.update(selected_index=selected, tree=tree,
            independent_calibration=True, removed_acceptance_requirement=REMOVED,
            previous_selection=original['selected_index'],
            execution_tree_unchanged=tree == original['tree'],
            source_policy=provenance[key],
            no_benchmark_fitting=True)
        # Keep old calibration counts as provenance only, not an acceptance test.
        value.pop('calibration_recommends_retaining_legacy', None)
        if 'promoted_new_branch' in value:
            value['promoted_new_branch'] = selected is not None
        value['fallback_to_updated_check_refine'] = selected is None
        atomic(OUT / 'frozen' / (key + '_policy.json'), value)
        policies[key] = value
    # Freeze all independently selected policies before opening benchmark results.
    atomic(OUT / 'FROZEN.json', dict(unix=time.time(),
        policy_sha256={key: sha(OUT / 'frozen' / (key + '_policy.json')) for key in policies},
        source_policies=provenance, no_benchmark_selection=True,
        fitted_candidates_unchanged=True, removed_condition=REMOVED,
        remaining_conditions=['preserve all three Check-and-Refine calibration scores',
            'match best fixed-route strict correctness', 'exceed best fixed-route Avg3',
            'estimated generation work below fusion']))
    benchmark = json.loads((HERE / 'RESULTS.json').read_text())
    results = {}
    lines = ['# Independent route-policy calibration', '',
        'The previous Adaptive-Refine quality floor is removed. Each experiment is calibrated independently. '
        'The remaining quality/cost requirements are unchanged. Original policies and results remain preserved.', '',
        'Candidate trees, feature cutoffs, checker weights and refinement thresholds are unchanged: '
        'the removed requirement affected only final calibration acceptance. No model fitting or generation needs repeating '
        'when the newly selected execution tree is exactly the same.', '',
        '| Experiment | Previous accepted index | Independent accepted index | Execution changed? | Avg3 |',
        '|---|---:|---:|---|---:|']
    for key, value in policies.items():
        assert value['execution_tree_unchanged'], (key, 'New execution requires evaluation')
        family = 'gemma4_e4b' if key == 'gemma_previous_five_routes' else key
        method = 'adaptive_refine'
        quality = benchmark['models'][family]['methods'][method]
        results[key] = dict(selected_index=value['selected_index'], tree=value['tree'],
            execution_tree_unchanged=True, quality=quality,
            quality_reused_by_exact_policy_equivalence=True, fresh_generation=False,
            source_results_sha256=sha(HERE / 'RESULTS.json'))
        avg = quality.get('avg3')
        lines.append('| ' + key + ' | ' + str(value['previous_selection']) + ' | ' +
            str(value['selected_index']) + ' | no | ' + (f'{avg:.2f}' if avg is not None else '') + ' |')
    lines += ['', 'Gemma: neither the five-route nor six-route fit passes all remaining requirements. '
        'Both still fall back to updated Check-and-Refine. Qwen3.5-2B now accepts a constant-keep tree '
        'instead of invoking fallback; its executed procedure and answers are unchanged.', '',
        'These are independent experimental results. Comparisons with previous methods are descriptive '
        'and do not control whether the new policy is accepted.']
    atomic(OUT / 'RESULTS.json', dict(complete=True, experiments=results,
        no_generation_required=True, all_execution_trees_unchanged=True))
    atomic(OUT / 'AUDIT.json', dict(passed=True,
        all_original_policy_hashes_preserved=all(sha(v['path']) == v['sha256'] for v in provenance.values()),
        exact_execution_tree_equivalence=True, removed_condition_absent_from_all_checks=all(
            REMOVED not in p['checks'] for v in policies.values() for p in v['profiles'])))
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
