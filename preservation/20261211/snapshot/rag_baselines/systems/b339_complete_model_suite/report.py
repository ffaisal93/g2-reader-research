"""The complete requested 5 x 7 table; missing quality stays blank."""
import json
import statistics
import time
from systems.b339_complete_model_suite.common import *

LABELS = dict(visual_rag='Visual RAG', text_rag='Textual RAG', visdom='Modality fusion',
    dr_v='DR-V', dr_vt='DR-VT', check_refine='Check-and-Refine', adaptive_refine='Adaptive-Refine')

# Completed answer files are published atomically and never rewritten. Keep
# only report fields in memory; the final audit independently rereads files.
_MEASUREMENTS = {}


def measurements(folder):
    values = {}
    for path in folder.glob('*.json'):
        if path not in _MEASUREMENTS:
            record = json.loads(path.read_text())
            if not record.get('complete'):
                continue
            _MEASUREMENTS[path] = dict(id=record['id'], modes={
                name: {k: value[k] for k in ['answer', 'wall_seconds']}
                for name, value in record['modes'].items()})
        record = _MEASUREMENTS[path]
        values[record['id']] = record
    return values


def main(state=None):
    from systems.b339_complete_model_suite.teacher import primary_key
    state = state or json.loads((HERE / 'STATE.json').read_text())
    manifest = json.loads((HERE / 'MANIFEST.json').read_text())
    rows = read(HERE / 'INPUTS.jsonl')
    graded = all((HERE / 'teacher' / ('COMPLETE_' + str(i) + '.json')).exists() for i in range(8))
    result = {}
    lines = ['# Five-model, seven-method evaluation', '', 'Phase: **' + state['phase'] + '**', '',
        'One measured run per question on the same 2,271 benchmark questions, BGE@7 text and five retrieved page images.',
        'Completed earlier measurements are retained with their original experiment provenance. New model sizes receive their own verification adapter, readouts and calibrated route policy.', '',
        '| Model | Method | Answers | Strict | Factual | Complete | Avg3 | Mean online s | Source |',
        '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for family, info in MODELS.items():
        result[family] = {}
        outputs = measurements(HERE / 'full' / family)
        for method in METHODS:
            previous = manifest['completed'][family].get(method)
            if previous:
                value = dict(previous['result'], source=previous['experiment'], complete=True, reused_completed_result=True)
            else:
                measured = outputs
                if family == 'q3vl_32b' and method in FIXED:
                    measured = measurements(HERE/'fixed'/family)
                values = [r['modes'][method] for r in measured.values() if method in r['modes']]
                value = dict(n=len(values), source='b339_complete_model_suite', complete=False)
                if values:
                    value['mean_seconds'] = statistics.mean(v['wall_seconds'] for v in values)
                if graded:
                    assert len(outputs) == 2271
                    labels = [json.loads((HERE / 'teacher/primary' /
                        (primary_key(row, outputs[row['id']]['modes'][method]['answer']) + '.json')).read_text())['judge'] for row in rows]
                    value['percentages'] = [100*sum(r[k] for r in labels)/2271 for k in KEYS]
                    value['avg3'] = statistics.mean(value['percentages'])
                    value['complete'] = True
            result[family][method] = value
            value['timing_profile'] = 'explicit_method_warmup' if previous else 'no_separate_method_warmup_first_request_effects_included'
            quality = [f'{v:.2f}' for v in value['percentages'] + [value['avg3']]] if 'percentages' in value else ['']*4
            seconds = f"{value['mean_seconds']:.3f}" if 'mean_seconds' in value else ''
            lines.append('| ' + info['name'] + ' | ' + LABELS[method] + ' | ' + str(value['n']) + ' | '
                + ' | '.join(quality) + ' | ' + seconds + ' | ' + value['source'] + ' |')
    complete_cells = sum(v['complete'] for methods in result.values() for v in methods.values())
    policy_outcomes = {}
    for family in MODELS:
        policy = json.loads(policy_path(family).read_text())
        constant_keep = policy.get('tree', {}).get('action') == 0
        policy_outcomes[family] = dict(promoted_new_branch=policy.get('promoted_new_branch', False),
            constant_check_and_refine=constant_keep, tree=policy['tree'])
    lines += ['', f'Fully scored cells: {complete_cells}/35.', '',
        'New work starts only after the shared-corpus Content Graph experiments (32B plus three model-specific small-model runs) passes its final audit. The earlier author-code run is paused at the user’s request. Content Graph construction belongs to that earlier experiment and is not required for these seven methods.',
        'Online timings exclude loading, training, offline indexing and judge calls. Initial BGE retrieval is precomputed, as in B334; DR-VT retains its Search-query retrieval in measured execution. The 32B generator and native checker each span two GPUs. Generation-service duration is not CUDA busy time.',
        'Timing protocol difference: the23 historical cells used a separate method warm-up pass. The12 new cells did not, so their recorded means include first-request effects. Avoid attributing small cross-run time differences to the method. A separate matched64-question warm timing panel is recorded in `../b346_matched_warm_timing/REPORT.md`; it is not the full-benchmark timing mean.',
        'Invalid source-teacher annotations are withheld from checker fitting. Policies are selected on public development data, with no benchmark reference or judge outcomes available online. A failed route-policy promotion retains Check-and-Refine and is reported explicitly.']
    constant_names = [MODELS[f]['name'] for f, p in policy_outcomes.items() if p['constant_check_and_refine']]
    lines += ['For ' + ', '.join(constant_names) + ', the frozen outer policy always chooses Check-and-Refine. These two method labels therefore use the same answering rule. Their independently measured runs can differ in wording, judged scores and wall time; those differences are not evidence of a route-policy benefit.']
    atomic(HERE / 'RESULTS.json', dict(models=result, complete_cells=complete_cells,
        all_quality_graded=complete_cells == 35, measured_runs=1, policy_outcomes=policy_outcomes, unix=time.time()))
    (HERE / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return complete_cells


if __name__ == '__main__':
    main()
