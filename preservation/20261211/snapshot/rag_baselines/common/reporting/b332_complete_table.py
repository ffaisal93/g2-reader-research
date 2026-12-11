"""Present corrected text methods alongside unchanged visual-only controls."""
import json
import shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'experiments/b332_question_pool'
LABELS={'visual_rag':'Visual RAG','text_rag':'Text RAG','visdom':'VisDoM control','dr_v':'DR-V','dr_vt':'DR-VT','compiled':'SCOPE-C'}


def main():
    current=json.loads((HERE/'RESULTS.json').read_text())
    baseline_path=ROOT/'experiments/b331_matched_baselines/RESULTS.json'
    baseline=json.loads(baseline_path.read_text())
    assert current['all_quality_graded'] and baseline['all_quality_graded']
    path=HERE/'REPORT.md'
    before=path.read_text()
    backup=HERE/'REPORT.before-full-table.md'
    if not backup.exists():shutil.copy2(path,backup)
    marker='<!-- COMPLETE_COMPARISON_END -->'
    detail=before.split(marker,1)[-1].lstrip() if marker in before else before
    for internal,label in LABELS.items():
        detail=detail.replace(' | '+internal+' | ',' | '+label+' | ')
    lines=['# Complete comparison with question-specific document pools','',
        'Visual RAG and DR-V are retained from B331: neither uses BM25 text, and their visual inputs passed the document-pool audit. The other four methods use the completed B332 corrected-pool reruns. Every row covers all 2,271 questions for its reader model. SCOPE-C is stored internally as `compiled`.', '',
        '| Model | Method | Cases | Strict | Factual | Complete | Avg3 | Mean s | Result source |',
        '|---|---|---:|---:|---:|---:|---:|---:|---|']
    models={}
    for family in ['q3','q35','gemma4_e4b']:
        models[family]={}
        for method,label in LABELS.items():
            retained=method in ['visual_rag','dr_v']
            value=(baseline if retained else current)['models'][family][method]
            assert value['n']==2271
            origin='B331, unchanged visual inputs' if retained else 'B332, corrected text pool'
            models[family][method]={**value,'display_name':label,'result_source':origin,'source_path':str(baseline_path if retained else HERE/'RESULTS.json')}
            cells=[f'{v:.2f}' for v in value['percentages']+[value['avg3']]]
            lines.append('| '+family+' | '+label+' | 2271 | '+' | '.join(cells)+f" | {value['mean_seconds']:.3f} | {origin} |")
    lines+=['','Times exclude model loading, warmup and initial precomputed retrieval. DR-VT includes its generated SEARCH-query retrieval. Measurements come from separate jobs; these are not paired same-host timings.','',marker,'',detail]
    path.write_text('\n'.join(lines).rstrip()+'\n')
    (HERE/'CURRENT_COMPARABLE_RESULTS.json').write_text(json.dumps(dict(models=models,all_quality_graded=True,all_questions_per_model=2271),indent=2)+'\n')
    print('Added 18-row complete comparison to',path)


if __name__=='__main__':main()
