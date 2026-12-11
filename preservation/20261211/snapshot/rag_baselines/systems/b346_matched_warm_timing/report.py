import math
import statistics
import time
from systems.b346_matched_warm_timing.common import *
from systems.b339_complete_model_suite.report import LABELS


def main(state):
    results = {}
    lines = ['# Matched warm timing panel', '', 'Phase: **' + state['phase'] + '**', '',
        'All seven methods use the same64 previously fixed questions per model, with every method explicitly warmed before measurement. This separate panel does not replace the 2,271-question quality scores or claim a full-benchmark timing mean.', '',
        '| Model | Method | Questions | Mean seconds | Median | P95 |', '|---|---|---:|---:|---:|---:|']
    complete = True
    for family, info in MODELS.items():
        records = [json.loads(p.read_text()) for p in (HERE / 'full' / family).glob('*.json')]
        results[family] = {}
        for method in METHODS:
            values = [r['modes'][method]['wall_seconds'] for r in records]
            value = dict(n=len(values))
            cells = ['', '', '']
            if len(values) == 64:
                assert all(math.isfinite(v) and v >= 0 for v in values)
                import numpy as np
                value.update(mean_seconds=statistics.mean(values), median_seconds=statistics.median(values), p95_seconds=float(np.quantile(values, .95)))
                cells = [f'{value[k]:.3f}' for k in ['mean_seconds', 'median_seconds', 'p95_seconds']]
            else:
                complete = False
            results[family][method] = value
            lines.append('| ' + info['name'] + ' | ' + LABELS[method] + ' | ' + str(len(values)) + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Initial BGE retrieval is precomputed; DR-VT Search-query retrieval and all source-checker work remain included. Fixed baselines leave their allocated checker devices idle. Per-question wall times include normal variation; small gaps are not evidence that identical answering rules have different algorithmic cost.']
    (HERE / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    atomic(HERE / 'RESULTS.json', dict(models=results, complete=complete, questions_per_model=64, separate_from_full_benchmark_quality=True, unix=time.time()))
    return complete


def audit():
    rows = read(HERE / 'INPUTS.jsonl')
    manifest = json.loads((HERE / 'MANIFEST.json').read_text())
    assert len(rows) == 64 and sha(HERE / 'INPUTS.jsonl') == manifest['input_sha256']
    for family in MODELS:
        for row in rows:
            record = json.loads((HERE / 'full' / family / stem(row)).read_text())
            assert record['complete'] and record['no_online_reference_or_teacher']
            assert set(record['modes']) == set(METHODS)
            assert record['source_config_sha256'] == sha(config_path(family))
            assert record['route_policy_sha256'] == sha(policy_path(family))
            for method, result in record['modes'].items():
                path = Path(result['warmup_record'])
                assert sha(path) == result['warmup_sha256']
                warm = json.loads(path.read_text())
                assert warm['excluded_from_measurement'] and set(warm['methods']) == set(METHODS)
                assert ':warm:' in warm['methods'][method]['cache_salt'] and ':measured:' in result['cache_salt']
                assert math.isfinite(result['wall_seconds']) and result['wall_seconds'] >= 0
    atomic(HERE / 'FINAL_AUDIT.json', dict(complete=True, models=5, methods=7, questions_per_model=64, matched_explicit_warmup=True, independent_fresh_method_calls=True, unix=time.time()))
