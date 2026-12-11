"""Historical vs corrected document-pool results; never replace old artifacts."""
import json
import statistics
from systems.b332_question_pool.run import ROOT, HERE, SOURCE, FAMILIES, METHODS, atomic


def main():
    graded = all((HERE / 'teacher' / ('COMPLETE_' + str(i) + '.json')).exists() for i in range(16))
    mapping = json.loads((HERE / 'teacher/PRIMARY_MAP.json').read_text()) if graded else {}
    old330 = json.loads((SOURCE / 'full/RESULTS.json').read_text())['models']
    old331 = json.loads((ROOT / 'experiments/b331_matched_baselines/RESULTS.json').read_text())['models']
    audit = json.loads((HERE / 'RETRIEVAL_AUDIT.json').read_text())
    lines = ['# Question-specific BM25 document-pool correction', '',
        'Only the text retrieval pool and its BM25 corpus statistics change. Same questions, extracted chunks, tokenizer, top-five retrieval, reader checkpoints, prompts, output caps, visual pages, and anonymous judge. No retraining or policy tuning. Old files remain unchanged.', '',
        f"Retrieval audit: {audit['questions']} questions; {audit['changed']} original-question top-five selections changed; {audit['old_questions_with_outside_chunks']} previously had chunks outside their allowed pool. All corrected chunks and existing visual pages pass document-membership checks.", '',
        'Timings exclude model loading and warmup. Text RAG, VisDoM and SCOPE-C use precomputed original-question chunks, so their times exclude initial retrieval. DR-VT includes SEARCH-based retrieval but excludes offline index construction. These are not complete corpus-to-answer latency figures. Historical/current jobs are separate allocations.', '',
        '| Model | Method | Cases | Old Avg3 | New Strict | New Factual | New Complete | New Avg3 | Δ Avg3 pp | Old mean s | New mean s |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    result = {}
    for family in FAMILIES:
        records = [json.loads(p.read_text()) for p in (HERE / 'full' / family).glob('*.json')]
        records = [r for r in records if r.get('complete')]
        measured = {}
        for method in METHODS:
            old = old330[family]['split']['fusion' if method == 'visdom' else 'compiled'] if method in ['visdom', 'compiled'] else old331[family][method]
            values = [r['modes'][method] for r in records]
            n = len(values)
            stats = dict(n=n, old=old)
            quality = ['pending'] * 5
            if values:
                times = sorted(v['wall_seconds'] for v in values)
                pos = .95 * (n - 1)
                lo, hi = int(pos), min(int(pos) + 1, n-1)
                stats.update(mean_seconds=statistics.mean(times), median_seconds=statistics.median(times), p95_seconds=times[lo]+(times[hi]-times[lo])*(pos-lo))
            if graded and n == 2271:
                labels = [json.loads((HERE / 'teacher/primary' / (mapping[family+'::'+method+'::'+r['id']]+'.json')).read_text())['judge'] for r in records]
                stats['percentages'] = [100 * sum(v[k] for v in labels)/n for k in ['correct','factually_correct','complete']]
                stats['avg3'] = statistics.mean(stats['percentages'])
                stats['delta_avg3_pp'] = stats['avg3'] - old['avg3']
                quality = [f'{v:.2f}' for v in stats['percentages']+[stats['avg3'],stats['delta_avg3_pp']]]
            lines.append('| '+family+' | '+method+' | '+str(n)+f" | {old['avg3']:.2f} | "+' | '.join(quality)+f" | {old['mean_seconds']:.3f} | "+(f"{stats['mean_seconds']:.3f}" if n else 'pending')+' |')
            measured[method] = stats
        result[family] = measured
    atomic(HERE / 'RESULTS.json', dict(models=result, all_quality_graded=graded))
    (HERE / 'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
