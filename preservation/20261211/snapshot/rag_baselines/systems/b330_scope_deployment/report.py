"""Report actual matched outputs and warm wall latency, retaining negative findings."""
import json
import numpy as np
from systems.b330_scope_deployment.audit import HERE,FAMILIES,read,atomic
from systems.b330_scope_deployment.collect import closed,stem


def main():
    rows=read(HERE/'BALANCED_INPUTS.jsonl');result={};keys=['correct','factually_correct','complete']
    dest=HERE/'balanced/teacher';mapping=json.loads((dest/'PRIMARY_MAP.json').read_text()) if (dest/'PRIMARY_MAP.json').exists() else {}
    graded=all((dest/('COMPLETE_'+str(i)+'.json')).exists() for i in range(4))
    text=['# Balanced SCOPE-C deployment comparison','',
        'Fixed 100 questions per model, 20 per dataset. Same-question/backend pairs share a node and allocation; backend order is counterbalanced. Original historical results remain separate.',
        '','Warm end-to-end wall times include the actual generated work and HF critic. Cold model loading and explicit warmups are excluded. HTTP duration is not GPU busy time or energy. Split SCOPE-C uses one generator GPU plus one critic GPU. vLLM fusion only needs the generator GPU; the critic remains resident and idle in this paired experiment. Two allocated GPU-seconds per wall second must not be presented as the standalone fusion cost.',
        '', '| Model | Paired cases | Backend | Method | Strict | Factual | Complete | Avg3 | Mean s | Median s | p95 s | Mean output tokens |',
        '|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for family in FAMILIES:
        selected=[r for r in rows if closed(family,r)];n=len(selected);stats={}
        if not n:continue
        paired={b:{r['id']:json.loads((HERE/'balanced'/b/family/stem(r)).read_text()) for r in selected} for b in ['native','split']}
        for backend in paired:
            for mode in ['compiled','fusion']:
                vals=[paired[backend][r['id']]['modes'][mode] for r in selected]
                times=[v['wall_seconds'] for v in vals]
                record=dict(n=n,mean_seconds=float(np.mean(times)),median_seconds=float(np.median(times)),p95_seconds=float(np.percentile(times,95)),
                    mean_generated_tokens=float(np.mean([sum(t.get('output_tokens',0) for t in v['trace']) for v in vals])))
                if graded:
                    grades=[json.loads((dest/'primary'/(mapping[backend+'::'+family+'::'+mode+'::'+r['id']]+'.json')).read_text())['judge'] for r in selected]
                    record['quality']={k:100*sum(g[k] for g in grades)/n for k in keys}
                    record['quality']['avg3']=sum(record['quality'].values())/3
                stats[backend+'_'+mode]=record
                metrics=[f"{record['quality'][k]:.2f}" for k in keys+['avg3']] if graded else ['pending']*4
                text.append('| '+family+' | '+str(n)+' | '+backend+' | '+mode+' | '+' | '.join(metrics+[f'{record[k]:.3f}' for k in ['mean_seconds','median_seconds','p95_seconds','mean_generated_tokens']])+' |')
        a=[paired['native'][r['id']]['modes']['compiled'] for r in selected];b=[paired['split'][r['id']]['modes']['compiled'] for r in selected]
        info=dict(n=n,methods=stats,exact_answers=sum(x['answer']==y['answer'] for x,y in zip(a,b)),
            same_outer_actions=sum(x['action']==y['action'] for x,y in zip(a,b)),
            dataset_counts={d:sum(r['dataset']==d for r in selected) for d in sorted({r['dataset'] for r in rows})})
        if graded and n==100:
            native=stats['native_compiled'];split=stats['split_compiled']
            info['operational_expansion_gate']=dict(avg3_retained=split['quality']['avg3']>=native['quality']['avg3'],
                individual_flags_within_2pp=all(split['quality'][k]>=native['quality'][k]-2-1e-9 for k in keys),
                mean_latency_improved=split['mean_seconds']<native['mean_seconds'])
            info['operational_expansion_passed']=all(info['operational_expansion_gate'].values())
            info['split_vs_vllm_fusion_avg3_pp']=split['quality']['avg3']-stats['split_fusion']['quality']['avg3']
        result[family]=info
    passed=graded and len(result)==3 and all(v.get('operational_expansion_passed',False) for v in result.values())
    atomic(HERE/'balanced/RESULTS.json',dict(families=result,all_quality_graded=graded,full_expansion_gate_passed=passed,
        operational_gate_not_population_noninferiority_proof=True,no_training_or_test_policy_retuning=True))
    text+=['','Quality remains pending until every anonymous label is valid.' if not graded else 'The expansion gate is operational; it is not a statistical noninferiority proof.',
        '', 'Full expansion gate: '+('passed' if passed else 'not passed / pending')+'.']
    (HERE/'balanced/REPORT.md').write_text('\n'.join(text)+'\n')
    return passed


if __name__=='__main__':main()
