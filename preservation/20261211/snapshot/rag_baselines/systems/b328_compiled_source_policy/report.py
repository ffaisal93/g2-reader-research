"""Report frozen transfer only after the independent confirmation is complete."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from systems.b328_compiled_source_policy.policy import HERE, FAMILIES
from systems.b323_drvt_completion.run import atomic

FLAGS = ['correct', 'factually_correct', 'complete']
ARMS = ['visual_rag', 'text_rag', 'fusion', 'dr_visual', 'dr_visual_text', 'scope', 'compiled']


def records(folder, expected):
    result = {}
    for family in FAMILIES:
        values = [json.loads(p.read_text()) for p in (folder/'records'/family).glob('*.json')]
        assert len(values) == expected and all(v['complete'] for v in values), (family, len(values))
        result[family] = sorted(values, key=lambda v:v['id'])
    return result


def interval(values, seed=328):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), size=(10000, len(a)))].mean(axis=1)
    return [float(x) for x in np.quantile(means, [.025,.975])]


def report(folder, expected, live):
    data = records(folder, expected)
    mapping = json.loads((folder/'teacher/PRIMARY_MAP.json').read_text())
    labels = {}
    for uid in set(mapping.values()):
        p = folder/'teacher/primary'/(uid+'.json')
        assert p.exists(), ('Missing judgment', p)
        label = json.loads(p.read_text())['judge']
        assert all(type(label[k]) is bool for k in FLAGS)
        labels[uid] = label
    result = dict(protocol='Frozen FIT/CAL policy; no fitting on these outcomes.',
        cohort='Independent source-held transfer' if live else 'Historically inspected full suite: frozen transfer, not untouched test',
        n_per_model=expected, policy_sha256=hashlib.sha256((HERE/'FROZEN.json').read_bytes()).hexdigest(), models={})
    lines = ['# Frozen compiled-policy transfer results', '', result['cohort']+'.', '',
        'QA base weights; trained source critic where executed. No online 27B. Native-HF protocol; separate from original vLLM results.', '']
    for family, values in data.items():
        quality = {}
        timing = {}
        arrays = {}
        for arm in ARMS:
            arrays[arm] = np.array([[labels[mapping[family+'::'+arm+'::'+v['id']]][k] for k in FLAGS] for v in values], dtype=int)
            count = arrays[arm].sum(axis=0)
            quality[arm] = dict(counts=count.tolist(), percentages=(100*count/expected).tolist(), avg3=float(100*count.sum()/(3*expected)))
            if live:
                timing[arm] = {k:float(np.mean([v['modes'][arm][k] for v in values])) for k in ['wall_seconds','gpu_seconds']}
        contrasts = {}
        for baseline in ARMS[:-1]:
            diff = arrays['compiled']-arrays[baseline]
            contrasts[baseline] = dict(metric_delta_pp=(100*diff.mean(axis=0)).tolist(),
                avg3_delta_pp=float(100*diff.mean()), paired_avg3_95CI_pp=interval(100*diff.mean(axis=1)),
                strict_repairs=int(((arrays['compiled'][:,0]==1)&(arrays[baseline][:,0]==0)).sum()),
                strict_regressions=int(((arrays['compiled'][:,0]==0)&(arrays[baseline][:,0]==1)).sum()))
            if live:
                contrasts[baseline]['work'] = {}
                for metric in ['wall_seconds','gpu_seconds']:
                    saved = [v['modes'][baseline][metric]-v['modes']['compiled'][metric] for v in values]
                    contrasts[baseline]['work'][metric] = dict(mean_saved=float(np.mean(saved)), paired_95CI=interval(saved),
                        percent_saved=100*float(np.mean(saved))/timing[baseline][metric])
        fixed = ['visual_rag','text_rag','fusion','dr_visual','dr_visual_text']
        gate = dict(preserves_scope_all3=bool(np.all(arrays['compiled'].sum(axis=0)>=arrays['scope'].sum(axis=0))),
            matches_best_fixed_strict=quality['compiled']['counts'][0]>=max(quality[a]['counts'][0] for a in fixed),
            matches_best_fixed_avg3=quality['compiled']['avg3']>=max(quality[a]['avg3'] for a in fixed))
        result['models'][family] = dict(quality=quality, mean_measured_cost=timing, paired_contrasts=contrasts, descriptive_quality_checks=gate)
        lines += ['## '+family, '', '| System | Strict | Factual | Complete | Avg3 | Mean wall s | Mean CUDA s |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for arm in sorted(ARMS,key=lambda a:quality[a]['avg3']):
            q=quality[arm]
            cost=timing.get(arm,{})
            lines.append('| '+arm+' | '+' | '.join(f'{x:.2f}' for x in q['percentages']+[q['avg3']])+' | '+
                ' | '.join(f'{cost[k]:.3f}' if k in cost else '—' for k in ['wall_seconds','gpu_seconds'])+' |')
        lines += ['', 'Descriptive quality checks: '+json.dumps(gate)+'.', '']
        if live:
            assert all(v['answers']['compiled']==v['answers']['eager'] for v in values)
            saved=[v['modes']['eager']['gpu_seconds']-v['modes']['compiled']['gpu_seconds'] for v in values]
            result['models'][family]['compilation_exact_output_parity']=True
            result['models'][family]['compilation_CUDA_saved_seconds']=dict(mean=float(np.mean(saved)),paired_95CI=interval(saved))
    lines += ['The quality checks are descriptive point estimates, not a significance claim. Paired intervals and repair/regression counts are in RESULTS.json.', '']
    if live:
        lines += ['48 sources: 32 new native papers in a small closed retrieval pool and 16 unused human ChartQA TRAIN images with a known image. This is not the full VisDoM retrieval benchmark.', '',
            'Cost includes actual attempted generation, critic and cache work on two resident replicas. Cold loading and separately recorded per-input warmup are excluded. CUDA intervals measure work, not energy, throughput or provisioned node-hours.', '']
    else:
        lines += ['Cached role outputs establish quality only; no serving-cost claim is inferred from cached-stage replay.', '']
    atomic(folder/'RESULTS.json',result)
    (folder/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(folder/'REPORT.md'),quality_checks={f:m['descriptive_quality_checks'] for f,m in result['models'].items()})))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cohort',choices=['fresh','benchmark']);a=p.parse_args()
    records(HERE/'fresh',48)
    assert json.loads((HERE/'fresh/teacher/PREPARATION.json').read_text())['groups']==144
    # Even the historical suite stays sealed until all fresh labels exist.
    freshmap=json.loads((HERE/'fresh/teacher/PRIMARY_MAP.json').read_text())
    assert all((HERE/'fresh/teacher/primary'/(uid+'.json')).exists() for uid in freshmap.values())
    report(HERE/a.cohort,48 if a.cohort=='fresh' else 2271,a.cohort=='fresh')
