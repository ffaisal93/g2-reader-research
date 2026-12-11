"""Post-run paired analysis; never used for checker fitting or selection."""
import collections
import statistics
from systems.b347_visual_text_confirmation.common import *
from systems.b347_visual_text_confirmation.report import KEYS
from systems.b339_complete_model_suite.teacher import primary_key
from systems.b344_check_refine_candidate_pilot.report import paired_interval


def main():
    assert json.loads((HERE / 'FINAL_AUDIT.json').read_text())['complete']
    rows = read(HERE / 'INPUTS.jsonl')
    excluded = set(json.loads((HERE / 'PILOT_IDS.json').read_text()))
    results = {}
    lines = ['# Full V+T confirmation: paired findings', '',
        'Avg3 is the mean of the frozen local judge’s correctness, factuality and completeness labels. The independent cohort excludes both 64-question screening panels. Neither checker was refitted after screening.', '',
        '| Model | Cohort | Questions | Original J+T Avg3 | New V+T Avg3 | Difference (pp) | Exploratory 95% interval | Wins / losses / ties |',
        '|---|---|---:|---:|---:|---:|---|---|']
    subset_lines = ['', '| Model | Subset | Questions | Original Avg3 | V+T Avg3 | Difference (pp) |',
        '|---|---|---:|---:|---:|---:|']
    for f in BASE_MODELS:
        observed = []
        for row in rows:
            new = json.loads((folder() / 'full' / f / stem(row)).read_text())['modes'][VARIANT]
            old = json.loads((ROOT / 'experiments/b339_complete_model_suite/full' / f / stem(row)).read_text())['modes']['check_refine']
            labels = []
            for answer, directory in [(new['answer'], HERE / 'teacher/primary'),
                                       (old['answer'], ROOT / 'experiments/b339_complete_model_suite/teacher/primary')]:
                label = json.loads((directory / (primary_key(row, answer) + '.json')).read_text())['judge']
                labels.append([int(label[k]) for k in KEYS])
            observed.append(dict(id=row['id'], dataset=row['dataset'], new=labels[0], old=labels[1],
                change=sum(labels[0])-sum(labels[1]), selected=new['selected'],
                refinement=new['refinement_executed'], answer_changed=new['answer'] != old['answer']))
        model = {}; results[f] = model
        for name in ['full', 'independent_confirmation']:
            cohort = [o for o in observed if name == 'full' or o['id'] not in excluded]
            oldavg = 100 * sum(sum(o['old']) for o in cohort)/(3*len(cohort))
            newavg = 100 * sum(sum(o['new']) for o in cohort)/(3*len(cohort))
            changes = [o['change'] for o in cohort]
            interval = paired_interval(cohort, changes)
            value = dict(n=len(cohort), original_avg3=oldavg, vt_avg3=newavg, delta_pp=newavg-oldavg,
                exploratory_paired_subset_stratified_bootstrap_95ci_pp=interval,
                wins=sum(d > 0 for d in changes), losses=sum(d < 0 for d in changes), ties=sum(d == 0 for d in changes),
                refinements=sum(o['refinement'] for o in cohort),
                selections=dict(collections.Counter(o['selected'] for o in cohort)),
                changed_answer_strings=sum(o['answer_changed'] for o in cohort))
            model[name] = value
            lines.append(f"| {f} | {name} | {len(cohort)} | {oldavg:.2f} | {newavg:.2f} | {newavg-oldavg:+.2f} | [{interval[0]:+.2f}, {interval[1]:+.2f}] | {value['wins']} / {value['losses']} / {value['ties']} |")
        for dataset in sorted({o['dataset'] for o in observed}):
            group = [o for o in observed if o['dataset'] == dataset]
            oldavg = 100*sum(sum(o['old']) for o in group)/(3*len(group))
            newavg = 100*sum(sum(o['new']) for o in group)/(3*len(group))
            model.setdefault('subsets', {})[dataset] = dict(n=len(group), original_avg3=oldavg, vt_avg3=newavg, delta_pp=newavg-oldavg)
            subset_lines.append(f'| {f} | {dataset} | {len(group)} | {oldavg:.2f} | {newavg:.2f} | {newavg-oldavg:+.2f} |')
        atomic(HERE / ('PAIRED_QUESTIONS_' + f + '.json'), observed)
    lines += subset_lines + ['',
        'Intervals resample questions within each subset (10,000 replicates, seed 344). They are exploratory, do not account for shared-document dependence and are not adjusted for multiple comparisons. Wins and losses compare the sum of three judge labels per question.', '',
        'The full comparison changes both candidate design and checker fitting. It therefore evaluates the complete replacement, rather than isolating the causal contribution of V+T drafts. The matched retrained J+T control is available on the second 64-question panel. Exact recorded generation stages are reused, so this run supports quality comparisons and does not supply new online latency measurements.']
    atomic(HERE / 'PAIRED_ANALYSIS.json', dict(models=results, posthoc_only=True))
    (HERE / 'FINDINGS.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
