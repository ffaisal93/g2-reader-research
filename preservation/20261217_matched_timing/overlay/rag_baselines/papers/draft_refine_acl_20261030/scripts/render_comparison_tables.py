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
             r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lrrrrr@{\hspace{12pt}}rrrr}',
             r'\toprule',
             r' & \multicolumn{5}{c}{Baselines} & \multicolumn{4}{c}{Proposed approaches}\\',
             r'\cmidrule(lr){2-6}\cmidrule(lr){7-10}', 'Model & ' + ' & '.join(HEADERS[m] for m in methods) + r'\\',
             r'\midrule']
    for family in FAMILIES:
        values = []
        for method in methods:
            score = models[family][method]['avg3']
            value = f'{score:.2f}'
            if abs(score - best[family]) < 1e-8:
                value = r'\textbf{' + value + '}'
            if show_time:
                seconds = models[family][method]['mean_seconds']
                value = r'\shortstack{' + value + r'\\(' + f'{seconds:.2f}' + r'\,s)}'
            values.append(value)
        lines.append(models[family]['joint']['model'] + ' & ' +
                     ' & '.join(values) + r'\\')
        if show_time and family != FAMILIES[-1]:
            lines.append(r'\addlinespace[2pt]')
    time_caption = (r' Mean answering time in seconds appears below each score in parentheses. '
                    r'Times use the same 64-question panel for all methods and exclude initial retrieval, '
                    r'model loading and warmup; additional retrieval and checking are included.' if show_time else '')
    lines += [r'\bottomrule', r'\end{tabular}',
              r'\caption{Overall Avg3 (\%) on all 2,271 VisDoMBench questions. '
              r'Avg3 is the mean of judged correctness, factuality and completeness, '
              r'pooled across questions. Bold marks the highest score in each model row. ' + time_caption + ' ' +
              r'Appendix~\ref{app:dataset-breakdown} reports dataset-level scores and answering times.}',
              r'\label{tab:current}', r'\end{table*}']
    (P / 'tables/current_comparison.tex').write_text('\n'.join(lines) + '\n')
    print('Rendered compact main table: five model rows by nine method columns.')


if __name__ == '__main__':
    main()
