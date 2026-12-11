"""Current runtime comparison, keeping historical quality separate."""
import json
import statistics
from systems.b331_matched_baselines.run import HERE, SOURCE, FAMILIES, METHODS, atomic


def main():
    graded = all((HERE / 'teacher' / ('COMPLETE_' + str(i) + '.json')).exists() for i in range(16))
    mapping = json.loads((HERE / 'teacher/PRIMARY_MAP.json').read_text()) if graded else {}
    current = json.loads((SOURCE / 'full/RESULTS.json').read_text())
    lines = ['# Current vLLM baseline and SCOPE-C comparison', '',
        'Four new baselines use the B330 serving profiles, questions, fixed pages, pixel cap, chat transport, and anonymous grading rubric. Algorithms retain their own prompts, output caps, and retrieval queries. B330 SCOPE-C/VisDoM results are reused unchanged.', '',
        'Times are measured complete warm requests, excluding model loading and explicit warmups. Different acquisition jobs supply the B330 and B331 rows: these are comparable profiles, not same-host paired timings. All pipeline steps are freshly executed within each baseline measurement.', '',
        '| Model | Method | Cases | Strict | Factual | Complete | Avg3 | Mean s | Median s | p95 s | Generator + critic GPUs |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    results = {}
    for family in FAMILIES:
        measured = {}
        for mode, name in [('compiled', 'SCOPE-C (B330)'), ('fusion', 'VisDoM control (B330)')]:
            v = current['models'][family]['split'][mode]
            lines.append('| ' + family + ' | ' + name + ' | 2271 | ' + ' | '.join(f'{x:.2f}' for x in v['percentages'] + [v['avg3']]) +
                ' | ' + ' | '.join(f'{v[k]:.3f}' for k in ['mean_seconds', 'median_seconds', 'p95_seconds']) + ' | ' + ('1 + 1' if mode == 'compiled' else '1 + 0') + ' |')
        records = [json.loads(p.read_text()) for p in (HERE / 'full' / family).glob('*.json')]
        for method in METHODS:
            values = [r['modes'][method] for r in records if r.get('complete')]
            n = len(values)
            if not n:
                lines.append('| ' + family + ' | ' + method + ' | 0 | pending | pending | pending | pending | — | — | — | 1 + 0 |')
                continue
            times = sorted(v['wall_seconds'] for v in values)
            # Linear-interpolated percentile, matching numpy.percentile default.
            rank = .95 * (n - 1)
            lo, hi = int(rank), min(int(rank) + 1, n - 1)
            stats = dict(n=n, mean_seconds=statistics.mean(times), median_seconds=statistics.median(times), p95_seconds=times[lo] + (times[hi] - times[lo]) * (rank - lo))
            quality = ['pending'] * 4
            if graded and n == 2271:
                labels = [json.loads((HERE / 'teacher/primary' / (mapping[family + '::' + method + '::' + r['id']] + '.json')).read_text())['judge'] for r in records]
                stats['percentages'] = [100 * sum(v[k] for v in labels) / n for k in ['correct', 'factually_correct', 'complete']]
                stats['avg3'] = statistics.mean(stats['percentages'])
                quality = [f'{x:.2f}' for x in stats['percentages'] + [stats['avg3']]]
            measured[method] = stats
            lines.append('| ' + family + ' | ' + method + ' | ' + str(n) + ' | ' + ' | '.join(quality) + ' | ' +
                ' | '.join(f'{stats[k]:.3f}' for k in ['mean_seconds', 'median_seconds', 'p95_seconds']) + ' | 1 + 0 |')
        results[family] = measured
    lines += ['', 'DR-VT retains its own SEARCH-based dataset-local BM25 retrieval, included in response time. Text RAG uses original-question chunks. Direct text/visual RAG caps are 256; DR solvers use 512; VisDoM readers/fusion use 512/1,000. These are complete-method comparisons, not equal-total-token-budget ablations.', '',
        'All B331 methods have one active model GPU. The allocation layout reserves a second idle GPU per worker to match B330 CPU/server density; it is not required by standalone baseline inference. Response time is not GPU busy time, energy, or throughput. Historical vLLM scores remain in the original tables.', '']
    atomic(HERE / 'RESULTS.json', dict(models=results, all_quality_graded=graded))
    (HERE / 'REPORT.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
