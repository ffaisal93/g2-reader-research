"""Actual target-panel cost, never inferred by replaying cached stage totals."""
import json
from systems.b328_compiled_source_policy.target_cost import HERE, POLICY, SOURCE, sha
from systems.b328_compiled_source_policy.policy import FAMILIES
from systems.b328_compiled_source_policy.report import records, interval, ARMS
from systems.b323_drvt_completion.run import atomic
import numpy as np


def main():
    values=records(HERE,20)
    report=dict(n_per_model=20,source_protocol_sha256=sha(HERE/'COLLECTION_PROTOCOL.json'),
        no_quality_tuning=True,actual_same_host_paired_measurement=True,models={})
    lines=['# Actual full-benchmark paired cost panel', '',
        '20 fixed questions per model: first4 per dataset in the original outcome-independent B322 cost panel. All8 algorithms execute on the same host with two warmed resident model replicas. Every attempted critic/cache/fallback stage is charged. Quality is reported separately on all2,271 questions.', '',
        'CUDA intervals measure work, not energy, throughput or provisioned GPU-hours. Cold loading and separately recorded per-input component warmup are excluded.', '']
    for family,rows in values.items():
        assert all(all(v['checks'].values()) for v in rows)
        means={arm:{k:float(np.mean([v['modes'][arm][k] for v in rows])) for k in ['wall_seconds','gpu_seconds']} for arm in ARMS+['eager']}
        contrasts={}
        for arm in ARMS[:-1]+['eager']:
            contrasts[arm]={}
            for metric in ['wall_seconds','gpu_seconds']:
                saved=[v['modes'][arm][metric]-v['modes']['compiled'][metric] for v in rows]
                hosts=sorted({v['host'] for v in rows})
                assert len(hosts)==5 and all(sum(v['host']==host for v in rows)==4 for host in hosts)
                host_means=[float(np.mean([s for v,s in zip(rows,saved) if v['host']==host])) for host in hosts]
                contrasts[arm][metric]=dict(mean_saved=float(np.mean(saved)),paired_question_bootstrap95CI=interval(saved),
                    paired_host_bootstrap95CI=interval(host_means),host_clusters=len(hosts),
                    percent_saved=100*float(np.mean(saved))/means[arm][metric])
        parity={}
        for arm in ARMS:
            matches=[]
            for v in rows:
                stem=__import__('hashlib').sha256(v['id'].encode()).hexdigest()+'.json'
                old=json.loads((POLICY/'benchmark/records'/family/stem).read_text())
                matches.append(v['answers'][arm]==old['answers'][arm])
            parity[arm]=dict(byte_exact=sum(matches),total=20)
        report['models'][family]=dict(mean_cost=means,compiled_savings_vs=contrasts,
            output_parity_to_frozen_full_quality=parity,
            all_same_eager_compiled_answers=all(v['answers']['eager']==v['answers']['compiled'] for v in rows),
            separately_recorded_component_warmup={k:sum(v['warmup'][a][k] for v in rows for a in v['warmup']) for k in ['wall_seconds','gpu_seconds']})
        lines+=['## '+family,'','| System | Mean wall s | Mean CUDA s |','|---|---:|---:|']
        for arm in ARMS+['eager']:
            lines.append('| '+arm+' | '+f"{means[arm]['wall_seconds']:.3f} | {means[arm]['gpu_seconds']:.3f} |")
        c=contrasts['fusion']
        lines+=['',f"Compiled vs VisDoM: {c['gpu_seconds']['percent_saved']:.2f}% less CUDA work; {c['wall_seconds']['percent_saved']:.2f}% less wall time.",
            '', 'Output parity to cached full-suite quality: '+json.dumps(parity)+'.', '']
    atomic(HERE/'RESULTS.json',report)
    (HERE/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(HERE/'REPORT.md'),fusion_work={f:m['compiled_savings_vs']['fusion'] for f,m in report['models'].items()})))


if __name__=='__main__':main()
