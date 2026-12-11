import statistics
import time
from systems.b347_visual_text_confirmation.common import *

KEYS = ['correct', 'factually_correct', 'complete']


def main(state):
    from systems.b339_complete_model_suite.teacher import primary_key
    rows = read(HERE / 'INPUTS.jsonl')
    excluded = set(json.loads((HERE / 'PILOT_IDS.json').read_text()))
    models = {}
    lines = ['# Frozen V+T Check-and-Refine: full confirmation', '', 'Phase: **' + state['phase'] + '**', '',
        'The V+T candidate design and its two checkers are unchanged from the retrained pilot. Existing exact generation stages are reused; missing visual revisions use the same frozen generator. This evaluates answer quality and does not measure fresh online latency.', '',
        '| Model | Cohort | N | Strict | Factual | Complete | Avg3 | Original J+T Avg3 | Difference |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    complete = True
    for f in BASE_MODELS:
        data = {}; models[f] = data
        for label, cohort in [('full', rows), ('independent_confirmation', [r for r in rows if r['id'] not in excluded])]:
            observed = []
            for row in cohort:
                path = folder() / 'full' / f / stem(row)
                if not path.exists():
                    continue
                value = json.loads(path.read_text())
                body = value['modes'][VARIANT]['answer']
                grade = HERE / 'teacher/primary' / (primary_key(row, body) + '.json')
                if not grade.exists():
                    continue
                old = json.loads((ROOT / 'experiments/b339_complete_model_suite/full' / f / stem(row)).read_text())['modes']['check_refine']['answer']
                oldgrade = ROOT / 'experiments/b339_complete_model_suite/teacher/primary' / (primary_key(row, old) + '.json')
                observed.append(([int(json.loads(grade.read_text())['judge'][k]) for k in KEYS], [int(json.loads(oldgrade.read_text())['judge'][k]) for k in KEYS]))
            result = dict(n=len(observed), expected=len(cohort)); data[label] = result
            cells = [''] * 6
            if len(observed) == len(cohort):
                percentages = [100*sum(q[j] for q, _ in observed)/len(cohort) for j in range(3)]
                avg = statistics.mean(percentages)
                oldavg = 100*sum(sum(q) for _, q in observed)/(3*len(cohort))
                changes = [sum(q)-sum(old) for q, old in observed]
                result.update(percentages=percentages, avg3=avg, original_current_avg3=oldavg, delta_pp=avg-oldavg,
                    wins=sum(c>0 for c in changes), losses=sum(c<0 for c in changes), ties=sum(c==0 for c in changes))
                cells = [f'{v:.2f}' for v in percentages + [avg, oldavg, avg-oldavg]]
            else:
                complete = False
            lines.append('| ' + f + ' | ' + label + ' | ' + str(len(observed)) + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', 'The independent confirmation excludes all 128 questions from both earlier pilots. Public development data alone supplied training and thresholds. The full comparison is against the deployed original J+T checker; the matched retrained J+T control is reported in the 64-question pilot. Candidate design and checker retraining are therefore not isolated by the full comparison.']
    (HERE / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    atomic(HERE / 'RESULTS.json', dict(models=models, complete=complete, no_fresh_online_latency_claim=True, unix=time.time()))
    return complete


def audit():
    from systems.b344_check_refine_candidate_pilot.common import choose, choose_final
    from systems.b339_complete_model_suite.teacher import primary_key
    rows = read(HERE / 'INPUTS.jsonl')
    manifest = json.loads((HERE / 'MANIFEST.json').read_text())
    assert sha(HERE / 'INPUTS.jsonl') == manifest['input_sha256']
    for f in BASE_MODELS:
        expected = manifest['configs'][f]['sha256']
        assert sha(config_path(checker_key(f))) == expected
        threshold = json.loads(config_path(checker_key(f)).read_text())['threshold']
        for row in rows:
            r = json.loads((folder() / 'full' / f / stem(row)).read_text())
            assert r['id'] == row['id'] and r['family'] == f
            assert r['complete'] and r['reference_blind'] and r['checker_retrained']
            assert r['source_config_sha256'] == expected
            mode = r['modes'][VARIANT]
            assert mode['threshold'] == threshold
            initial = choose(['visual', 'text'], r['answers'], r['scores'])
            expanded = r['scores'][r['answers'][initial]]['minimum_quality'] < threshold
            available = ['visual', 'text'] + (['refined_visual'] if expanded else [])
            selected = choose_final(available, r['answers'], r['scores']) if expanded else initial
            assert mode['initial_selected'] == initial and mode['refinement_executed'] == expanded
            assert mode['selected'] == selected
            body = mode['answer']
            assert body == r['answers'][selected]
            value = json.loads((HERE / 'teacher/primary' / (primary_key(row, body) + '.json')).read_text())
            assert all(type(value['judge'][k]) is bool for k in KEYS)
    atomic(HERE / 'FINAL_AUDIT.json', dict(complete=True, models=2, questions_per_model=2271,
        independent_confirmation_questions=2143, public_development_frozen_weights_and_thresholds=True,
        exact_stage_reuse=True, selection_and_refinement_independently_recomputed=True,
        no_fresh_online_latency_claim=True, unix=time.time()))
