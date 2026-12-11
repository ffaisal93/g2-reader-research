"""Plain CSV exports and one index for the completed comparison artifacts."""
import csv
import time
from systems.b345_candidate_checker_retraining.common import ROOT, HERE, atomic, sha
import json


def write_csv(path, fields, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def quality(value):
    return dict(zip(['strict_pct', 'factual_pct', 'complete_pct'], value.get('percentages', ['', '', ''])), avg3=value.get('avg3', ''))


def main():
    index = {}
    names = ['b339_complete_model_suite', 'b344_check_refine_candidate_pilot', 'b345_candidate_checker_retraining', 'b346_matched_warm_timing', 'b347_visual_text_confirmation']
    for name in names:
        folder = ROOT / 'experiments' / name
        path = folder / 'RESULTS.json'
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        rows = []
        for family, model in result['models'].items():
            methods = model['variants'] if 'variants' in model else model
            for method, value in methods.items():
                row = dict(model=family, method=method, n=value['n'], **quality(value))
                for key in ['mean_seconds', 'median_seconds', 'p95_seconds', 'source', 'timing_profile',
                            'delta_avg3_pp', 'delta_vs_original_pp', 'delta_vs_retrained_control_pp',
                            'wins', 'losses', 'ties', 'refinements', 'mean_generation_calls_proxy', 'original_current_avg3', 'delta_pp', 'expected']:
                    row[key] = value.get(key, '')
                rows.append(row)
        fields = ['model', 'method', 'n', 'strict_pct', 'factual_pct', 'complete_pct', 'avg3']
        if name.startswith('b339'):
            fields += ['mean_seconds', 'source', 'timing_profile']
        elif name.startswith('b346'):
            fields = ['model', 'method', 'n', 'mean_seconds', 'median_seconds', 'p95_seconds']
        elif name.startswith('b347'):
            fields += ['expected', 'original_current_avg3', 'delta_pp', 'wins', 'losses', 'ties']
        else:
            fields += ['delta_avg3_pp', 'delta_vs_original_pp', 'delta_vs_retrained_control_pp', 'wins', 'losses', 'ties', 'refinements', 'mean_generation_calls_proxy']
        write_csv(folder / 'RESULTS.csv', fields, rows)
        audit = folder / 'FINAL_AUDIT.json'
        index[name] = dict(report=str(folder / 'REPORT.md'), results=str(path), csv=str(folder / 'RESULTS.csv'),
            complete=audit.exists() and json.loads(audit.read_text()).get('complete') is True,
            result_sha256=sha(path), rows=len(rows))
        if (folder / 'FINDINGS.md').exists():
            index[name]['paired_findings'] = str(folder / 'FINDINGS.md')
    graph = ROOT / 'experiments/b341_global_model_suite'
    index['g2_shared_graph_suite'] = dict(report=str(graph / 'REPORT.md'), results=str(graph / 'RESULTS.json'),
        complete=(graph / 'FINAL_AUDIT.json').exists())
    atomic(HERE / 'ALL_RESULTS_INDEX.json', dict(experiments=index, generated_unix=time.time()))


if __name__ == '__main__':
    main()
