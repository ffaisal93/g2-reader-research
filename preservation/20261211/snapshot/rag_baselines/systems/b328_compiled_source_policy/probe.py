"""Technical paired execution on fixed FIT cases; no new quality selection."""
import argparse
import hashlib
import itertools
import json
import os
import random
import socket
import time

from systems.b328_compiled_source_policy.policy import HERE, ROOT, FAMILIES, resolve, known_from_retrieval, sha
from systems.b323_drvt_completion.run import read, atomic

SOURCE = ROOT / 'experiments/b324_clean_global_options'


def cache_target(family, row):
    """Technical expectation only; never used by the live serving class."""
    stem = hashlib.sha256(row['id'].encode()).hexdigest() + '.json'
    actor = json.loads((SOURCE / 'records' / family / stem).read_text())
    feat = json.loads((SOURCE / 'features' / family / stem).read_text())
    def rank(arm):
        return feat['ranking'][feat['arm_indices'][arm]]
    available = ['joint'] + (['text'] if actor['answers']['text'].strip() else [])
    choice = max(available, key=lambda a: (rank(a), -['joint', 'text', 'refined'].index(a)))
    expanded = min(feat['probabilities'][feat['arm_indices'][choice]]) < feat['config']['threshold']
    if expanded:
        available = [a for a in ['joint', 'text', 'refined'] if actor['answers'][a].strip()] or ['joint']
        choice = max(available, key=lambda a: (rank(a), -['joint', 'text', 'refined'].index(a)))
    return actor, actor['answers'][choice], rank(choice), bool(expanded)


def prepare():
    assert not (HERE / 'technical/INPUTS.jsonl').exists()
    frozen = json.loads((HERE / 'FROZEN.json').read_text())
    fit = [r for r in read(SOURCE / 'INPUTS.jsonl') if r['split'] == 'fit']
    fixtures = []
    for family in FAMILIES:
        policy = json.loads((HERE / 'frozen' / (family + '_policy.json')).read_text())
        candidates = []
        for row in fit:
            actor, scope, ranking, expanded = cache_target(family, row)
            values = known_from_retrieval(policy['tree'], row)
            values[19] = ranking
            action = resolve(policy['tree'], values)
            alternative = actor['answers'].get({1: 'visual_expert', 2: 'fusion'}.get(action, ''), '')
            final = scope if action == 0 or not alternative.strip() else alternative
            candidates.append(dict(row=row, expected=dict(scope=scope, action=action, final=final,
                fusion=actor['answers']['fusion'], rank=ranking, expanded=expanded,
                fallback_empty=action != 0 and not alternative.strip()),
                sort=hashlib.sha256(('328-technical::' + row['id']).encode()).hexdigest()))
        selected = []
        # Branch/empty-output/pixel-path coverage uses FIT outputs, not correctness.
        predicates = [lambda c: c['expected']['action'] == 0,
                      lambda c: c['expected']['action'] != 0 and not c['expected']['fallback_empty'],
                      lambda c: c['expected']['fallback_empty'],
                      lambda c: len(c['row']['candidate_pages']) == 5,
                      lambda c: len(c['row']['candidate_pages']) == 1]
        for predicate in predicates:
            options = sorted((c for c in candidates if predicate(c) and c not in selected), key=lambda c: c['sort'])
            if options:
                selected.append(options[0])
            if len(selected) == 4:
                break
        for candidate in sorted(candidates, key=lambda c: c['sort']):
            if len(selected) == 4:
                break
            if candidate not in selected:
                selected.append(candidate)
        assert len(selected) == 4
        for item in selected:
            fixtures.append(dict(family=family, **item))
    path = HERE / 'technical/INPUTS.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in fixtures))
    atomic(HERE / 'technical/PROTOCOL.json', dict(n=12, cases_per_family=4,
        fixture_sha256=sha(path), frozen_policy_sha256=sha(HERE / 'FROZEN.json'),
        FIT_only=True, correctness_labels_not_used_for_case_selection=True,
        purpose='Real eager/compiled parity including nonempty/empty fallback and native/chart input paths.',
        no_policy_fitting_or_promotion_on_these_measurements=True))


def run(a):
    from systems.b328_compiled_source_policy.serve import Pair
    protocol = json.loads((HERE / 'technical/PROTOCOL.json').read_text())
    assert sha(HERE / 'FROZEN.json') == protocol['frozen_policy_sha256']
    assert sha(HERE / 'technical/INPUTS.jsonl') == protocol['fixture_sha256']
    family = FAMILIES[a.family_index]
    fixtures = [r for r in read(HERE / 'technical/INPUTS.jsonl') if r['family'] == family]
    fixture = fixtures[a.worker]
    path = HERE / 'technical/records' / family / (hashlib.sha256(fixture['row']['id'].encode()).hexdigest() + '.json')
    if path.exists() and json.loads(path.read_text()).get('complete'):
        return
    pair = Pair(family, a.model)
    # Same fixed FIT warmup for all paired modes; no confirmation inputs.
    warm = next(r for r in read(SOURCE / 'INPUTS.jsonl') if r['split'] == 'fit' and len(r['candidate_pages']) == 5)
    warm = {k: warm[k] for k in ['question', 'candidate_pages', 'policy_chunks']}
    pair.scope(warm)
    pair.fusion(warm)
    row = {k: fixture['row'][k] for k in ['question', 'candidate_pages', 'policy_chunks']}
    modes = ['scope', 'eager', 'compiled', 'fusion']
    random.Random('328-counterbalance::' + family + fixture['row']['id']).shuffle(modes)
    measured = {}
    for mode in modes:
        if time.time() > float(os.environ.get('SLURM_JOB_END_TIME', 'inf')) - 180:
            raise TimeoutError('Leave technical case unresolved rather than report a partial timing pair.')
        measured[mode] = pair.scope(row) if mode == 'scope' else pair.fusion(row) if mode == 'fusion' else pair.execute_policy(row, compiled=mode == 'compiled')
    expected = fixture['expected']
    checks = dict(scope_byte_exact=measured['scope']['answer'] == expected['scope'],
        fusion_byte_exact=measured['fusion']['answer'] == expected['fusion'],
        eager_byte_exact=measured['eager']['answer'] == expected['final'],
        compiled_byte_exact=measured['compiled']['answer'] == expected['final'],
        same_eager_compiled_action=measured['eager']['action'] == measured['compiled']['action'] == expected['action'],
        empty_guard_parity=measured['eager']['empty_fallback_guard'] == measured['compiled']['empty_fallback_guard'] == expected['fallback_empty'])
    if expected['action'] == 1 and not expected['fallback_empty']:
        checks['early_visual_avoids_scope'] = not measured['compiled']['scope_executed'] and measured['eager']['scope_executed']
    for result in measured.values():
        for stage in result['trace']:
            stage.pop('hidden', None)
    atomic(path, dict(id=fixture['row']['id'], family=family, modes=measured, order=modes,
        checks=checks, complete=all(checks.values()), host=socket.gethostname(),
        job=os.environ.get('SLURM_JOB_ID'), warmup_excluded=True,
        actual_measured_execution=True, not_an_independent_quality_test=True))
    assert all(checks.values()), checks
    pair.pool.shutdown()
    print(json.dumps(dict(family=family, id=fixture['row']['id'], checks=checks)), flush=True)


def report():
    records = [json.loads(p.read_text()) for p in (HERE / 'technical/records').glob('*/*.json')]
    assert all(r['complete'] and all(r['checks'].values()) for r in records), 'A technical parity case failed.'
    summary = dict(completed=len(records), required=12, all_available_checks_pass=True,
                   not_a_quality_or_benchmark_cost_claim=True)
    if len(records) == 12:
        atomic(HERE / 'technical/PASSED.json', summary)
    atomic(HERE / 'technical/STATUS.json', summary)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare', 'run', 'report'])
    parser.add_argument('--family-index', type=int)
    parser.add_argument('--worker', type=int)
    parser.add_argument('--model')
    args = parser.parse_args()
    prepare() if args.phase == 'prepare' else report() if args.phase == 'report' else run(args)
