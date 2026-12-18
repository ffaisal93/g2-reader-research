"""Render the compact main-paper comparison from the verified full-benchmark ledger."""
from pathlib import Path
import json

P = Path(__file__).resolve().parents[1]
FAMILIES = ['q3', 'q35', 'q35_4b', 'gemma4_e4b', 'q3vl_32b']
HEADERS = {
    'visual_rag': r'\shortstack{Visual\\RAG}',
    'text_rag': r'\shortstack{Textual\\RAG}',
    'joint': r'\shortstack{Joint\\RAG}',
    'visdom': r'\shortstack{Modality\\fusion}',
    'g2_reader': r'G$^2$-Reader',
    'dr_v': 'DR-V',
    'dr_vt': 'DR-VT',
    'check_refine': r'\shortstack{Check-and-\\Refine}',
    'adaptive_refine': r'\shortstack{Adaptive-\\Refine}',
}


def main():
    ledger = json.loads((P / 'data/main_comparison_verified.json').read_text())
    models = ledger['models']
    show_time = bool(ledger.get('matched_timing', {}).get('complete'))
    if show_time:
        assert all(c['timing_n'] == 64 and c.get('timing_source') == 'b361_matched_all_method_timing'
                   for f in FAMILIES for c in models[f].values())
    methods = list(models[FAMILIES[0]])
    best = {f: max(models[f][m]['avg3'] for m in methods) for f in FAMILIES}
    lines = [r'\begin{table*}[t]', r'\centering\footnotesize',
             r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{lrrrrr@{\hspace{12pt}}rrrr}', r'\toprule']

    def header(title):
        lines.extend([
            r'\multicolumn{10}{l}{\textbf{' + title + r'}}\\',
            r'\addlinespace[2pt]',
            r' & \multicolumn{5}{c}{Baselines} & \multicolumn{4}{c}{Proposed approaches}\\',
            r'\cmidrule(lr){2-6}\cmidrule(lr){7-10}',
            'Model & ' + ' & '.join(HEADERS[m] for m in methods) + r'\\',
            r'\midrule'])

    header(r'(a) Answer quality: Avg3 (\%) $\uparrow$')
    for family in FAMILIES:
        values = []
        for method in methods:
            score = models[family][method]['avg3']
            value = f'{score:.2f}'
            if abs(score - best[family]) < 1e-8:
                value = r'\textbf{' + value + '}'
            values.append(value)
        lines.append(models[family]['joint']['model'] + ' & ' +
                     ' & '.join(values) + r'\\')

    if show_time:
        lines.extend([r'\midrule', r'\addlinespace[4pt]'])
        header(r'(b) Mean answering time: seconds $\downarrow$')
        for family in FAMILIES:
            values = [f"{models[family][m]['mean_seconds']:.2f}" for m in methods]
            lines.append(models[family]['joint']['model'] + ' & ' +
                         ' & '.join(values) + r'\\')

    caption = (r'(a) Avg3 (\%) on all 2,271 VisDoMBench questions: the mean of judged '
               r'correctness, factuality and completeness, pooled across questions. '
               r'Bold marks the highest quality score in each model row.')
    if show_time:
        caption += (r' (b) Mean answering time on the same 64-question panel for all methods; '
                    r'lower is faster. Initial retrieval, model loading and warmup are excluded; '
                    r'additional retrieval and checking are included.')
    caption += r' Appendix~\ref{app:dataset-breakdown} reports dataset-level scores and answering times.'
    lines += [r'\bottomrule', r'\end{tabular}', r'\caption{' + caption + '}',
              r'\label{tab:current}', r'\end{table*}']
    (P / 'tables/current_comparison.tex').write_text('\n'.join(lines) + '\n')
    print('Rendered compact main table: five model rows by nine method columns.')


if __name__ == '__main__':
    main()
