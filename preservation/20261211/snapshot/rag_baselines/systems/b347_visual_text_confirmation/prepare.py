import concurrent.futures
import hashlib
from systems.b347_visual_text_confirmation.common import *


def main():
    if (HERE / 'MANIFEST.json').exists():
        return
    pilot = ROOT / 'experiments/b345_candidate_checker_retraining'
    assert json.loads((pilot / 'FINAL_AUDIT.json').read_text())['complete']
    assert json.loads((ROOT / 'experiments/b339_complete_model_suite/FINAL_AUDIT.json').read_text())['complete']
    for name in ['frontier', 'logs', 'tasks', 'teacher/primary']:
        (HERE / name).mkdir(parents=True, exist_ok=True)
    source = ROOT / 'experiments/b339_complete_model_suite/INPUTS.jsonl'
    rows = read(source)
    assert len(rows) == 2271
    (HERE / 'INPUTS.jsonl').write_bytes(source.read_bytes())
    (HERE / 'GOLD.jsonl').write_bytes((ROOT / 'experiments/b322_scope_fullbenchmark/DIAGNOSTIC.jsonl').read_bytes())
    excluded = {r['id'] for name in ['b344_check_refine_candidate_pilot', 'b345_candidate_checker_retraining']
                for r in read(ROOT / 'experiments' / name / 'INPUTS.jsonl')}
    assert len(excluded) == 128
    atomic(HERE / 'PILOT_IDS.json', sorted(excluded))
    previous_inputs = {n: {r['id']: r for r in read(ROOT / 'experiments' / n / 'INPUTS.jsonl')}
                       for n in ['b331_matched_baselines', 'b334_bge7']}
    for row in rows:
        for n, old in previous_inputs.items():
            assert row['question'] == old[row['id']]['question'] and row['candidate_pages'] == old[row['id']]['candidate_pages']
            if n == 'b334_bge7':
                assert row['policy_chunks'] == old[row['id']]['policy_chunks'] and row['allowed_documents'] == old[row['id']]['allowed_documents']
    configs = {}
    for family in BASE_MODELS:
        for name in ['banks', 'full', 'locks']:
            (folder() / name / family).mkdir(parents=True, exist_ok=True)
        path = config_path(checker_key(family))
        configs[family] = dict(path=str(path), sha256=sha(path))
        for row in read(pilot / 'INPUTS.jsonl'):
            src = pilot / 'variant_runs' / VARIANT / 'full' / family / stem(row)
            value = json.loads(src.read_text())
            assert value['source_config_sha256'] == sha(path)
            value['reused_pilot_record'] = dict(path=str(src), sha256=sha(src))
            atomic(folder() / 'full' / family / stem(row), value)
    from systems.b344_check_refine_candidate_pilot.run import stage_request, stages_from
    from systems.b139_shared_prefix_controller.run import BASE_SYSTEM

    def needed(item):
        family, row = item
        if (folder() / 'full' / family / stem(row)).exists():
            return None
        baseline_path = ROOT / 'experiments/b331_matched_baselines/full' / family / stem(row)
        current_path = ROOT / 'experiments/b339_complete_model_suite/full' / family / stem(row)
        baseline = json.loads(baseline_path.read_text())
        current = json.loads(current_path.read_text())
        direct = stages_from(baseline, 'visual_rag')['direct_visual']['answer']
        old = stages_from(baseline, 'dr_v')
        if old['direct_visual']['answer'] == direct:
            return None
        chosen = stages_from(current, 'check_refine')
        ground = chosen['ground']['answer'] if 'ground' in chosen else old['ground']['answer']
        user = 'Original question:\n' + row['question'] + '\n\nDirect visual answer draft:\n' + direct + '\n\nGrounded evidence note:\n' + ground
        request = stage_request(family, 'refined_visual', BASE_SYSTEM, user, None, 512)
        digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        for name, bank_folder in [('b345_candidate_checker_retraining', 'variant_runs/visual_text_pair'), ('b344_check_refine_candidate_pilot', '')]:
            bank = ROOT / 'experiments' / name / bank_folder / 'banks' / family / stem(row)
            if bank.exists():
                value = json.loads(bank.read_text())
                if value.get('stages', {}).get('refined_visual', {}).get('request_sha256') == digest:
                    atomic(folder() / 'banks' / family / stem(row), value)
                    return None
        return dict(id=row['id'], family=family, request=request, request_sha256=digest)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pending = list(pool.map(needed, [(f, r) for f in BASE_MODELS for r in rows]))
    for family in BASE_MODELS:
        selected = [v for v in pending if v and v['family'] == family]
        (HERE / ('GENERATION_' + family + '.jsonl')).write_text(''.join(json.dumps(v) + '\n' for v in selected))
    atomic(HERE / 'MANIFEST.json', dict(questions=2271, variant=VARIANT,
        configs=configs, input_sha256=sha(HERE / 'INPUTS.jsonl'), public_fit_and_calibration_only=True,
        no_refitting_after_pilot=True, pilot_rows_reused_per_model=64,
        independent_confirmation_questions=2143, both_pilot_cohorts_excluded_from_confirmation=True,
        generation_counts={f: sum(v is not None and v['family']==f for v in pending) for f in BASE_MODELS},
        generation='Reuse only identical anchored generation stages. Precompute missing visual Edit responses without judge labels. Native checker replay refuses any unexpected generation.',
        comparison='Full comparison against deployed original J+T. Matched newly retrained J+T remains available in the pilot; the full comparison does not isolate architecture from checker retraining.',
        timing='Quality confirmation with exact-stage reuse, not a fresh online latency measurement.',
        decision='Originally requested V+T design; advanced after positive point differences for both models on the retrained64-question pilot. No thresholds, weights or routes changed from that pilot.'))
    atomic(HERE / 'STATE.json', dict(phase='confirming_frozen_visual_text', submissions=[]))
    print('Prepared frozen V+T confirmation:', {f: sum(v is not None and v['family']==f for v in pending) for f in BASE_MODELS})


if __name__ == '__main__':
    main()
