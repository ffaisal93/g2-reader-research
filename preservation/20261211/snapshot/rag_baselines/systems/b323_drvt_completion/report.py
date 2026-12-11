"""Separate diagnostic accounting from any future train/CAL policy selection."""
import json
import numpy as np
from systems.b323_drvt_completion.run import HERE, OLD, ROOT, FAMILIES, atomic

KEYS = ['correct', 'factually_correct', 'complete']


def labels(folder, uid):
    v = json.loads((folder / (uid + '.json')).read_text())['judge']
    assert all(type(v[k]) is bool for k in KEYS)
    return np.array([int(v[k]) for k in KEYS])


def diagnose(include_drvt=False):
    oldmap = json.loads((OLD / 'teacher/PRIMARY_MAP.json').read_text())
    newmap = json.loads((HERE / 'teacher/PRIMARY_MAP.json').read_text()) if include_drvt else {}
    out = {}
    for f in FAMILIES:
        rows = [json.loads(p.read_text()) for p in (OLD / 'records' / f).glob('*.json')]
        assert len(rows) == 2271 and all(r['complete'] for r in rows)
        scores = {}
        for arm in ['joint', 'text', 'refined', 'scope', 'b116_visual', 'fusion1000']:
            scores[arm] = np.array([labels(OLD / 'teacher/primary', oldmap[f + '::' + arm + '::' + r['id']]) for r in rows])
        if include_drvt:
            scores['drvt'] = np.array([labels(HERE / 'teacher/primary', newmap[f + '::' + r['id']]) for r in rows])
        correct_pool = np.stack([scores[a][:, 0] for a in ['joint', 'text', 'refined']])
        oracle = correct_pool.max(0)
        fusion = scores['fusion1000'][:, 0]
        scope = scores['scope'][:, 0]
        expanded = np.array([bool(r['modes']['adaptive']['refinement_executed']) for r in rows])
        routes = np.array([r['modes']['adaptive']['route'] for r in rows])
        gate_misses = (~expanded) & (scores['refined'][:, 0] == 1) & (scope == 0)
        within_observed = []
        for i in range(2271):
            available = correct_pool[:3 if expanded[i] else 2, i]
            within_observed.append(bool(available.max() and not scope[i]))
        v = dict(n=2271, strict_correct_counts={a: int(s[:, 0].sum()) for a, s in scores.items()},
                 JTR_strict_oracle_count=int(oracle.sum()),
                 fusion_correct_JTR_all_wrong=int(((fusion == 1) & (oracle == 0)).sum()),
                 JTR_correct_fusion_wrong=int(((fusion == 0) & (oracle == 1)).sum()),
                 available_correct_but_scope_selected_wrong=int(sum(within_observed)),
                 unexecuted_refinement_correct_scope_wrong=int(gate_misses.sum()),
                 scope_repairs_vs_fusion=int(((scope == 1) & (fusion == 0)).sum()),
                 scope_harms_vs_fusion=int(((scope == 0) & (fusion == 1)).sum()),
                 counts={a: s.sum(0).tolist() for a, s in scores.items()},
                 avg3={a: float(s.mean() * 100) for a, s in scores.items()},
                 route_counts={str(i): int((routes == i).sum()) for i in range(3)})
        out[f] = v
    path = 'RESULTS.json' if include_drvt else 'PRE_DRVT_DIAGNOSIS.json'
    atomic(HERE / path, dict(models=out, diagnostic_only=True,
             not_training_or_threshold_selection=True, oracle_not_deployable=True,
             no_causal_attribution_from_overlap_counts=True, complete_drvt=include_drvt))
    return out


def report():
    out = diagnose(True)
    lines = ['# Restored DR-VT comparison in the native SCOPE setup', '',
             'All2,271 questions per model. The original missing-only DR-VT algorithm '
             'uses the cached native visual draft/SEARCH/LOCATE/GROUND, original '
             'SEARCH-based dataset-local BM25 top5, original text grounding512 '
             'and original preserving solver512. These are native-HF BF16/SDPA '
             'measurements, not a replacement for the historical vLLM paper scores. '
             'Source metadata, prompts, and old scores are preserved. No full-service '
             'latency is inferred from reuse of cached stages.', '']
    names = dict(scope='SCOPE', fusion1000='Matched VisDoM (fusion1000)',
                 b116_visual='DR-V native rerun', drvt='DR-VT native rerun')
    for f, r in out.items():
        lines += ['## ' + f, '', '| System | Strict | Factual | Complete | Avg3 |',
                  '|---|---:|---:|---:|---:|']
        for a in sorted(names, key=lambda k: r['avg3'][k]):
            v = [100 * n / r['n'] for n in r['counts'][a]] + [r['avg3'][a]]
            lines.append('| ' + names[a] + ' | ' + ' | '.join('%.2f%%' % n for n in v) + ' |')
        lines += ['', 'Diagnostic strict counts: fusion correct while every J/T/R '
                  'candidate is wrong: %d; an actually observed correct candidate '
                  'exists but SCOPE chooses incorrectly: %d; unexecuted refinement '
                  'would be correct while SCOPE is wrong: %d. Categories can overlap. '
                  'These are retrospective explanations, not online oracle gates.' %
                  (r['fusion_correct_JTR_all_wrong'], r['available_correct_but_scope_selected_wrong'],
                   r['unexecuted_refinement_correct_scope_wrong']), '']
    (HERE / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    p = ROOT / 'training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md'
    text = p.read_text()
    start, end = '<!-- NATIVE DRVT COMPLETION START -->', '<!-- NATIVE DRVT COMPLETION END -->'
    block = start + '\n\n' + '\n'.join(lines) + '\n\n' + end
    if start in text:
        text = text[:text.index(start)] + block + text[text.index(end) + len(end):]
    else:
        text += '\n\n' + block + '\n'
    p.write_text(text)


if __name__ == '__main__':
    import sys
    report() if '--complete' in sys.argv else diagnose(False)
