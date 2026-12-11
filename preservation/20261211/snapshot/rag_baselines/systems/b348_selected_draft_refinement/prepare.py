from collections import Counter
from systems.b348_selected_draft_refinement.common import *


def main():
    if (HERE/'MANIFEST.json').exists():
        return
    from systems.b139_shared_prefix_controller.run import BASE_SYSTEM
    from systems.b323_drvt_completion.run import parse_answer
    assert 'a direct visual answer draft' in BASE_SYSTEM
    system = BASE_SYSTEM.replace('a direct visual answer draft', 'an initial answer draft')
    for name in ['logs', 'frontier', 'tasks', 'teacher/primary']:
        (HERE/name).mkdir(parents=True, exist_ok=True)
    (HERE/'EDITOR_SYSTEM.txt').write_text(system)
    excluded = set(json.loads((OLD/'PILOT_IDS.json').read_text()))
    rows = read(OLD/'INPUTS.jsonl')
    selections = {}; eligible_counts = {}; configs = {}; ids = set()
    for f in BASE_MODELS:
        for stage in ['generation', 'full', 'locks']:
            (HERE/stage/f).mkdir(parents=True, exist_ok=True)
        all_affected = []
        eligible = []
        for row in rows:
            r = base_record(f, row); mode = r['modes'][VARIANT]
            if mode['initial_selected'] == 'text' and mode['refinement_executed']:
                all_affected.append(row)
                if row['id'] not in excluded:
                    eligible.append(row)
        counts = Counter(r['dataset'] for r in eligible)
        # Balanced sampling is fixed without accessing reference answers or
        # judge labels. It is conditional on the deployed trigger, not errors.
        selected = []
        datasets = sorted(counts)
        for i, dataset in enumerate(datasets):
            candidates = sorted([r for r in eligible if r['dataset']==dataset],
                key=lambda r: hashlib.sha256(('348-anchor:'+f+':'+r['id']).encode()).hexdigest())
            n = 128//len(datasets)+int(i < 128%len(datasets))
            assert len(candidates) >= n, (f, dataset, len(candidates), n)
            selected.extend(candidates[:n])
        assert len(selected)==128
        requests = []
        for row in selected:
            r = base_record(f, row)
            candidates = [OLD/'replay/banks'/f/stem(row), ROOT/'experiments/b345_candidate_checker_retraining/variant_runs/visual_text_pair/banks'/f/stem(row)]
            bank_path = next(p for p in candidates if p.exists() and 'refined_visual' in json.loads(p.read_text())['stages'])
            old = json.loads(bank_path.read_text())['stages']['refined_visual']
            assert old['request']['system'] == BASE_SYSTEM
            user = old['request']['user']
            prefix = 'Original question:\n'+row['question']+'\n\nDirect visual answer draft:\n'+r['answers']['visual']+'\n\nGrounded evidence note:\n'
            assert user.startswith(prefix), row['id']
            ground = user[len(prefix):]
            assert (parse_answer(old['value']['answer']) or r['answers']['visual']) == r['answers']['refined_visual']
            req = dict(id=row['id'], ground=ground, source_bank=str(bank_path), source_bank_sha256=sha(bank_path),
                baseline_record_sha256=sha(OLD/'replay/full'/f/stem(row)), system_sha256=hashlib.sha256(system.encode()).hexdigest(),
                users={arm: editor_prompt(row['question'],r['answers']['visual' if arm=='neutral_visual' else 'text'],ground) for arm in ARMS})
            atomic(HERE/'generation'/f/('request_'+stem(row)), req)
            requests.append(req)
            ids.add(row['id'])
        (HERE/('INPUTS_'+f+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in selected))
        selections[f] = dict(n=128, datasets=dict(Counter(r['dataset'] for r in selected)), ids=[r['id'] for r in selected])
        eligible_counts[f] = dict(all_affected=len(all_affected), after_excluding_pilots=len(eligible), datasets=dict(counts))
        configs[f] = dict(path=str(config_path(checker_key(f))), sha256=sha(config_path(checker_key(f))))
    (HERE/'GOLD.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in read(OLD/'GOLD.jsonl') if r['question_id'] in ids))
    atomic(HERE/'MANIFEST.json', dict(models=list(BASE_MODELS), selections=selections, eligibility=eligible_counts,
        configs=configs, samples_per_model=128, outcome_blind_selection=True, excludes_both_previous_pilots=True,
        checker_and_threshold_frozen=True, changed_stage='Edit only; same cached Search/Locate/Ground note.',
        arms=dict(current='Existing visual-anchored editor with original wording.', neutral_visual='Visual draft, modality-neutral editor.',
            neutral_text='Higher-ranked textual draft, identical modality-neutral editor.'),
        neutral_prompt_control=True, no_new_retrieval=True, no_fresh_online_latency_claim=True,
        primary_comparison='neutral_text versus neutral_visual; current visual is an additional deployment comparator.',
        inference='Frozen checker chooses among original V, original T and the new revision. Empty revisions fall back to their anchor.',
        scope='Conditional diagnostic on text-selected refinement-triggered questions; not a full-benchmark estimate.'))
    atomic(HERE/'STATE.json', dict(phase='prepared', submissions=[]))
    print(json.dumps(dict(eligible=eligible_counts, samples={f:128 for f in BASE_MODELS})), flush=True)


if __name__ == '__main__':
    main()
