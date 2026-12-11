"""Report the single fixed80-case cost replication, independently of pilot20."""
import json
from pathlib import Path
import numpy as np
from systems.b328_compiled_source_policy.cost_replication import HERE, POLICY, ROOT, read, atomic, sha
from systems.b328_compiled_source_policy.report import interval
from systems.b317_shared_adaptive_serving.report import source_components, intervals


def main():
    rows=sorted([json.loads(p.read_text()) for p in (HERE/'records').glob('*.json')],key=lambda r:r['id'])
    assert len(rows)==80 and all(r['complete'] and all(r['checks'].values()) for r in rows)
    inputs={r['id']:r for r in read(HERE/'INPUTS.jsonl')}
    metadata={qid:dict(candidate_pages=[dict(document_id=Path(p['path']).parent.name) for p in r['candidate_pages']],
        policy_chunks=[dict(document=Path(str(c['document'])).stem) for c in r['policy_chunks']]) for qid,r in inputs.items()}
    source=source_components(rows,metadata);hosts=[r['host'] for r in rows]
    views=[dict(modes=dict(adaptive=r['modes']['compiled'],fusion=r['modes']['fusion'])) for r in rows]
    result=dict(n=80,independent_of_initial20=True,not_pooled=True,single_fixed_replication=True,
        protocol_sha256=sha(HERE/'PROTOCOL.json'),all_frozen_full_quality_parity=True,
        mean_cost={a:{k:float(np.mean([r['modes'][a][k] for r in rows])) for k in ['wall_seconds','gpu_seconds']} for a in ['compiled','fusion']},
        comparisons={},source_components=len(set(source)),host_clusters=len(set(hosts)))
    for metric in ['wall_seconds','gpu_seconds']:
        saved=[r['modes']['fusion'][metric]-r['modes']['compiled'][metric] for r in rows]
        result['comparisons'][metric]=dict(mean_saved=float(np.mean(saved)),paired_question95CI_seconds=interval(saved),
            host_bootstrap=intervals(views,metric,'fusion',hosts),source_component_bootstrap=intervals(views,metric,'fusion',source))
    result['work_savings_supported_by_both_cluster_intervals']=all(result['comparisons']['gpu_seconds'][k]['ci95_percent'] is not None and result['comparisons']['gpu_seconds'][k]['ci95_percent'][0]>0 for k in ['host_bootstrap','source_component_bootstrap'])
    result['descriptive_request_distributions']={metric:dict(
        methods={a:{'p50':float(np.quantile([r['modes'][a][metric] for r in rows],.5)),
                    'p95':float(np.quantile([r['modes'][a][metric] for r in rows],.95))} for a in ['compiled','fusion']},
        requests_where_compiled_uses_less=sum(r['modes']['compiled'][metric]<r['modes']['fusion'][metric] for r in rows),
        requests_where_compiled_uses_more=sum(r['modes']['compiled'][metric]>r['modes']['fusion'][metric] for r in rows)) for metric in ['wall_seconds','gpu_seconds']}
    atomic(HERE/'RESULTS.json',result)
    lines=['# Independent fixed80 Gemma cost replication','',
        'The initial20-question cost pilot is not pooled into this replication. These are all80 remaining questions in the original frozen100 panel, without outcome/action/cost filters. The policy, weights, prompts and token budgets are unchanged. No references or teacher calls occur online.', '',
        '| Method | Mean wall seconds | Mean CUDA seconds |','|---|---:|---:|']
    for a in ['fusion','compiled']:lines.append('| '+a+' | '+f"{result['mean_cost'][a]['wall_seconds']:.3f} | {result['mean_cost'][a]['gpu_seconds']:.3f} |")
    for metric in ['wall_seconds','gpu_seconds']:
        c=result['comparisons'][metric];lines+=['',metric+': '+json.dumps(c)+'.']
    lines+=['','All80 actual outputs from both algorithms reproduce their frozen full-suite quality answers byte for byte. All attempted critic/cache/fallback work is charged. Cold loading and separately recorded exact-input warmup are excluded. CUDA work is not energy, throughput or provisioned node-hours.', '',
        'Source components join requests sharing any provided visual or textual source. Small component counts limit population inference. No additional data-dependent extension is planned for this replication.', '']
    (HERE/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
