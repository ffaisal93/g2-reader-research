"""Historical vs corrected document-pool results; never replace old artifacts."""
import json
import statistics
from systems.b334_bge7.run import ROOT, HERE, SOURCE, FAMILIES, METHODS, atomic


def main():
    graded = all((HERE / 'teacher' / ('COMPLETE_' + str(i) + '.json')).exists() for i in range(16))
    mapping = json.loads((HERE / 'teacher/PRIMARY_MAP.json').read_text()) if graded else {}
    bm25 = json.loads((ROOT / 'experiments/b332_question_pool/RESULTS.json').read_text())['models']
    old331 = json.loads((ROOT / 'experiments/b331_matched_baselines/RESULTS.json').read_text())['models']
    audit = json.loads((HERE / 'RETRIEVAL_AUDIT.json').read_text())
    lines = ['# BGE-1.5 top7 versus question-scoped BM25 top5', '',
        'BGE-base-en-v1.5 top7 versus B332 question-scoped BM25 top5. Same source chunks, allowed documents, reader weights, policies, prompts, output caps, visual pages and judge. Both retriever and chunk count change. No training or retuning.', '',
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
            old = bm25[family][method]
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
            lines.append('| '+family+' | '+{'compiled':'SCOPE-C','visdom':'VisDoM control','text_rag':'Text RAG','dr_vt':'DR-VT'}[method]+' | '+str(n)+f" | {old['avg3']:.2f} | "+' | '.join(quality)+f" | {old['mean_seconds']:.3f} | "+(f"{stats['mean_seconds']:.3f}" if n else 'pending')+' |')
            measured[method] = stats
        result[family] = measured
    atomic(HERE / 'RESULTS.json', dict(models=result, all_quality_graded=graded))
    if graded:
        full=['# Full BGE-1.5@7 comparison', '', 'Visual RAG and DR-V retain B331 visual-only results; text-dependent methods use BGE@7. Changes from B332 are both the retriever and the number of text chunks. All rows cover 2,271 questions.', '', '| Model | Method | Strict | Factual | Complete | Avg3 | Mean s |', '|---|---|---:|---:|---:|---:|---:|']
        names={'visual_rag':'Visual RAG','text_rag':'Text RAG','visdom':'VisDoM control','dr_v':'DR-V','dr_vt':'DR-VT','compiled':'SCOPE-C'}
        for family in FAMILIES:
            for method,label in names.items():
                value=old331[family][method] if method in ['visual_rag','dr_v'] else result[family][method]
                full.append('| '+family+' | '+label+' | '+' | '.join(f'{v:.2f}' for v in value['percentages']+[value['avg3']])+f" | {value['mean_seconds']:.3f} |")
        lines=full+['','']+lines
    (HERE / 'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
