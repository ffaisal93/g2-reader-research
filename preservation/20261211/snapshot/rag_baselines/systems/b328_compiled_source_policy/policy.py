"""Freeze train/CAL policies and resolve only predicates whose inputs exist."""
import hashlib
import json
from pathlib import Path
import shutil
import time

from systems.b323_drvt_completion.run import ROOT, atomic, sha
from systems.b324_clean_global_options.postfit import provenance

HERE = ROOT / 'experiments/b328_compiled_source_policy'
LEARNER = ROOT / 'experiments/b327_full_information_policy'
FAMILIES = ['q3', 'q35', 'gemma4_e4b']


def features_used(tree):
    if 'action' in tree:
        return set()
    return {tree['feature']} | features_used(tree['left']) | features_used(tree['right'])


def actions_used(tree):
    if 'action' in tree:
        return {tree['action']}
    return actions_used(tree['left']) | actions_used(tree['right'])


def resolve(tree, available):
    """None requests the missing observation; never substitute a future value."""
    node = tree
    while 'action' not in node:
        feature = node['feature']
        if feature not in available:
            return None
        node = node['left'] if available[feature] <= node['threshold'] else node['right']
    return node['action']


def known_from_retrieval(tree, row):
    requested = features_used(tree) & {37, 38, 39, 40}
    return {37 + i: v for i, v in enumerate(provenance(row)) if 37 + i in requested} if requested else {}


def freeze():
    assert not (HERE / 'FROZEN.json').exists(), 'Never refreeze after confirmation.'
    (HERE / 'frozen').mkdir(parents=True, exist_ok=True)
    for folder in ['frontier', 'logs', 'technical', 'fresh']:
        (HERE / folder).mkdir(exist_ok=True)
    results = json.loads((LEARNER / 'DEVELOPMENT_RESULTS.json').read_text())
    policies = {}
    for family in FAMILIES:
        saved = json.loads((LEARNER / 'policies' / (family + '.json')).read_text())
        index = saved['selected_index']
        # No evidence for a new branch -> retain the pre-existing reference.
        # This is not a claim that this checkpoint passed new CAL promotion.
        tree = saved['trees'][index] if index is not None else dict(action=0, count=234)
        assert features_used(tree) <= {19, 37, 38, 39, 40}
        assert actions_used(tree) <= {0, 1, 2}
        policy = dict(tree=tree, calibrated_profile=saved['selected'],
            promoted_new_branch=index is not None,
            no_promotion_means_exact_existing_scope=index is None,
            features_sorted=sorted(features_used(tree)),
            decision_inputs='Only supplied retrieval metadata and, when needed, the already-observed selected SCOPE source-ranking score.',
            actions=['keep SCOPE', 'structured visual reader', 'VisDoM fusion1000'])
        atomic(HERE / 'frozen' / (family + '_policy.json'), policy)
        shutil.copyfile(ROOT / 'experiments/b317_shared_adaptive_serving/frozen' / (family + '.json'), HERE / 'frozen' / (family + '.json'))
        policies[family] = dict(policy_sha256=sha(HERE / 'frozen' / (family + '_policy.json')),
            source_config_sha256=sha(HERE / 'frozen' / (family + '.json')),
            promoted_new_branch=index is not None)
    code = list((ROOT / 'systems/b328_compiled_source_policy').glob('*.py'))
    code += list((HERE / 'frontier').glob('*'))
    atomic(HERE / 'FROZEN.json', dict(unix=time.time(), policies=policies,
        learner_protocol_sha256=sha(LEARNER / 'PROTOCOL.json'),
        learner_results_sha256=sha(LEARNER / 'DEVELOPMENT_RESULTS.json'),
        code_sha256={str(p.relative_to(ROOT)): sha(p) for p in code if p.is_file()},
        selection='One FIT-group-CV policy learner and CAL promotion rule for every checkpoint; no new eligible branch retains the existing SCOPE route.',
        two_of_three_new_CAL_promotions=True, not_all_three_new_CAL_floors_passed=True,
        compilation='Evaluate predicates as soon as their declared inputs exist; execute SCOPE only if required for a predicate, for KEEP, or for the explicit empty-fallback guard.',
        output_policy_unchanged_by_compilation=True,
        no_online_27B_or_extra_generated_router_call=True,
        technical_parity='Compare eager and compiled actual execution on fixed FIT cases before confirmation.',
        confirmation='Reserve unused source papers/images by fixed hash after this freeze; no outcome-driven replacement or tuning.',
        timing='Same-host counterbalanced actual warm execution; charge all verification, cache copies and attempted fallback calls. Compare fixed fusion and strongest static controls. CUDA intervals are not energy or provisioned GPU-hours.',
        benchmark_note='Historical full suite has already been inspected. Any later full-suite report is frozen transfer evaluation, not an untouched development test.',
        no_verified_cross_model_success=True))


if __name__ == '__main__':
    freeze()
