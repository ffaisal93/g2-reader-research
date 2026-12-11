"""Analyze saved candidate scores against existing, exact-rubric judgments.

No generation, grading, checker calls or fitting is performed by this script.
"""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from systems.b347_visual_text_confirmation.common import *
from systems.b339_complete_model_suite.teacher import primary_key
from systems.b294_matched_fusion_control.grade import judge_module

KEYS = ['correct', 'factually_correct', 'complete']
CACHES = ['b347_visual_text_confirmation', 'b345_candidate_checker_retraining',
          'b344_check_refine_candidate_pilot', 'b339_complete_model_suite',
          'b334_bge7', 'b331_matched_baselines', 'b336_qwen35_4b_baselines']


def association(x, y):
    if len(set(x)) < 2 or len(set(y)) < 2:
        return dict(n=len(x), pearson=None, spearman=None, auc=None)
    return dict(n=len(x), pearson=float(pearsonr(x, y).statistic),
                spearman=float(spearmanr(x, y).statistic),
                auc=float(roc_auc_score(y, x)) if set(y) <= {0, 1} else None)


def summarize(values):
    if not values:
        return dict(n=0)
    correct = sum(v[0] for v in values)
    return dict(n=len(values), correct=correct, strict_pct=100*correct/len(values),
                avg3=100*sum(sum(v) for v in values)/(3*len(values)))


def main():
    rows = read(HERE/'INPUTS.jsonl')
    gold = {r['question_id']: r for r in read(HERE/'GOLD.jsonl')}
    system = judge_module().SYSTEM
    directories = {name: {p.name: p for p in (ROOT/'experiments'/name/'teacher/primary').glob('*.json')}
                   for name in CACHES}
    cache = {}

    def label(row, body):
        if not body.strip():
            return dict(values=[0, 0, 0], source='deterministic_empty')
        prompt = 'Candidate type: final_answer\nQuestion: '+row['question']+'\nReference answer: '+gold[row['id']]['reference_answer']+'\nCandidate:\n'+body
        digest = hashlib.sha256((system+prompt).encode()).hexdigest()
        if digest in cache:
            return cache[digest]
        filename = primary_key(row, body)+'.json'
        for name in CACHES:
            path = directories[name].get(filename)
            if path is None:
                continue
            v = json.loads(path.read_text())
            if v.get('prompt_sha256') != digest or v.get('finish_reason', 'stop') != 'stop':
                continue
            if all(type(v.get('judge', {}).get(k)) is bool for k in KEYS):
                cache[digest] = dict(values=[int(v['judge'][k]) for k in KEYS], source=name)
                return cache[digest]
        cache[digest] = None
        return None

    models = {}
    report = ['# Existing-score diagnostic: visual versus textual drafts', '',
        'No model calls or new labels. Candidate answers are matched to existing judgments by question/answer key and exact rubric, question, reference and candidate prompt hash. Empty answers count as failures.', '',
        '| Model | Paired labels / 2,271 | Visual strict | Text strict | Higher-ranked draft strict | Best-of-two strict | One correct: checker picks it |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for f in BASE_MODELS:
        records = []
        for row in rows:
            r = json.loads((folder()/'full'/f/stem(row)).read_text())
            mode = r['modes'][VARIANT]
            a = r['answers']
            item = dict(id=row['id'], dataset=row['dataset'], selected=mode['initial_selected'],
                        refinement_executed=mode['refinement_executed'], final_selected=mode['selected'],
                        labels={}, scores={}, label_sources={})
            for arm in ['visual', 'text', 'refined_visual']:
                if arm not in a:
                    continue
                value = label(row, a[arm])
                item['labels'][arm] = value['values'] if value else None
                item['label_sources'][arm] = value['source'] if value else None
                score = r['scores'].get(a[arm])
                if score:
                    item['scores'][arm] = {k: score[k] for k in ['ranking_score', 'quality_probabilities', 'minimum_quality']}
            value = label(row, mode['answer'])
            assert value is not None, 'Delivered answer must already have a final label'
            item['final_label'] = value['values']
            records.append(item)
        paired = [r for r in records if r['labels']['visual'] is not None and r['labels']['text'] is not None]
        single = [r for r in paired if r['labels']['visual'][0] != r['labels']['text'][0]]
        picked = [r['labels'][r['selected']] for r in paired]
        oracle = [[max(r['labels']['visual'][k], r['labels']['text'][k]) for k in range(3)] for r in paired]
        # Only the strict column is used for the best-of-two oracle: component
        # maxima can combine different candidates, so do not report its Avg3.
        comparisons = {arm: summarize([r['labels'][arm] for r in paired]) for arm in ['visual', 'text']}
        comparisons['higher_ranked'] = summarize(picked)
        comparisons['strict_oracle'] = dict(n=len(paired), strict_pct=100*sum(v[0] for v in oracle)/len(paired)) if paired else dict(n=0)
        out = dict(n=len(records), paired_n=len(paired), selection_counts=dict(Counter(r['selected'] for r in records)),
                   paired_selection_counts=dict(Counter(r['selected'] for r in paired)), comparison=comparisons,
                   all_candidate_label_coverage={arm: sum(r['labels'][arm] is not None for r in records) for arm in ['visual', 'text']},
                   correctness_cases=dict(Counter(('V'+str(r['labels']['visual'][0])+'_T'+str(r['labels']['text'][0])) for r in paired)),
                   exactly_one_correct=dict(n=len(single), correct_selections=sum(r['labels'][r['selected']][0] for r in single),
                       selection_accuracy_pct=100*sum(r['labels'][r['selected']][0] for r in single)/len(single) if single else None))
        out['exactly_one_correct']['always_text_accuracy_pct'] = 100*sum(r['labels']['text'][0] for r in single)/len(single) if single else None
        out['exactly_one_correct']['always_visual_accuracy_pct'] = 100*sum(r['labels']['visual'][0] for r in single)/len(single) if single else None
        out['per_arm_available_labels'] = {arm: summarize([r['labels'][arm] for r in records if r['labels'][arm] is not None]) for arm in ['visual', 'text']}
        out['rank_margin_vs_quality_difference'] = association(
            [r['scores']['visual']['ranking_score']-r['scores']['text']['ranking_score'] for r in paired if 'text' in r['scores']],
            [sum(r['labels']['visual'])-sum(r['labels']['text']) for r in paired if 'text' in r['scores']])
        out['rank_margin_discriminates_only_correct_modality'] = association(
            [r['scores']['visual']['ranking_score']-r['scores']['text']['ranking_score'] for r in single if 'text' in r['scores']],
            [r['labels']['visual'][0] for r in single if 'text' in r['scores']])
        out['chosen_score_vs_correctness'] = association(
            [r['scores'][r['selected']]['ranking_score'] for r in paired], [v[0] for v in picked])
        out['chosen_minimum_quality_vs_correctness'] = association(
            [r['scores'][r['selected']]['minimum_quality'] for r in paired], [v[0] for v in picked])
        out['by_selected_modality'] = {arm: summarize([r['labels'][arm] for r in paired if r['selected'] == arm]) for arm in ['visual', 'text']}
        text_refine = [r for r in paired if r['selected'] == 'text' and r['refinement_executed']]
        text_only = [r for r in text_refine if r['labels']['text'][0] and not r['labels']['visual'][0]]
        out['text_selected_but_visual_anchored_refinement'] = dict(n=len(text_refine),
            initial=summarize([r['labels']['text'] for r in text_refine]), final=summarize([r['final_label'] for r in text_refine]),
            initially_correct_then_wrong=sum(r['labels']['text'][0] and not r['final_label'][0] for r in text_refine),
            initially_wrong_then_correct=sum(not r['labels']['text'][0] and r['final_label'][0] for r in text_refine),
            text_correct_visual_wrong_n=len(text_only),
            text_correct_visual_wrong_final_correct=sum(r['final_label'][0] for r in text_only))
        atomic(HERE/('RANKING_QUESTIONS_'+f+'.json'), records)
        models[f] = out
        if paired:
            report.append(f"| {f} | {len(paired)} | {comparisons['visual']['strict_pct']:.2f} | {comparisons['text']['strict_pct']:.2f} | {comparisons['higher_ranked']['strict_pct']:.2f} | {comparisons['strict_oracle']['strict_pct']:.2f} | {out['exactly_one_correct']['selection_accuracy_pct']:.2f}% ({out['exactly_one_correct']['correct_selections']}/{len(single)}) |")
        print(f, json.dumps(out), flush=True)
    report += ['', 'Strict correctness uses the existing reference-conditioned judge. All methods in a row use the same paired-label subset. Missing labels are not failures. Coverage is incomplete and favors text-selected cases, so these comparisons are subject to selection bias.', '',
        '| Model | Only one draft correct | Always pick text | Checker picks correct draft | Rank-margin / quality-difference Spearman correlation |',
        '|---|---:|---:|---:|---:|']
    for f, out in models.items():
        one = out['exactly_one_correct']
        report.append(f"| {f} | {one['n']} | {one['always_text_accuracy_pct']:.2f}% | {one['selection_accuracy_pct']:.2f}% | {out['rank_margin_vs_quality_difference']['spearman']:.3f} |")
    report += ['', 'The rank margin is visual ranking score minus textual ranking score. The quality difference is the sum of the visual draft’s three judge labels minus the textual draft’s corresponding sum. Positive association means the checker tends to favor the better draft.', '',
        '| Model | Text selected and refinement runs | Initially correct, finally wrong | Initially wrong, finally correct | Text alone correct: still correct after final selection |',
        '|---|---:|---:|---:|---:|']
    for f, out in models.items():
        v = out['text_selected_but_visual_anchored_refinement']
        report.append(f"| {f} | {v['n']} | {v['initially_correct_then_wrong']} | {v['initially_wrong_then_correct']} | {v['text_correct_visual_wrong_final_correct']}/{v['text_correct_visual_wrong_n']} |")
    report += ['', 'The final selection can retain the textual draft; the refined answer does not automatically replace it. The observed losses therefore reflect the existing refinement-plus-selection procedure. A text-anchored refinement has not been generated or evaluated. These statistics support testing that alternative but cannot predict its accuracy.', '',
        'Cross-question ranking-score correlations in the JSON are descriptive because ranking was trained within each question. No thresholds, checkers or policies were refitted from this analysis.']
    atomic(HERE/'RANKING_DIAGNOSTIC.json', dict(models=models, existing_labels_only=True, new_model_calls=0))
    (HERE/'RANKING_DIAGNOSTIC.md').write_text('\n'.join(report)+'\n')


if __name__ == '__main__':
    main()
