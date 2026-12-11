"""Full-suite S/F/C and Avg3; preserve the frozen reference regardless of outcome."""
import hashlib,json
from collections import Counter
import numpy as np
from systems.b322_scope_fullbenchmark.data import HERE,FAMILIES,ARMS,NAMES,ROOT,read,atomic,sha
KEYS=['correct','factually_correct','complete']
def main():
    mapping=json.loads((HERE/'teacher/PRIMARY_MAP.json').read_text());inputs={r['id']:r for r in read(HERE/'INPUTS.jsonl')};panel=set(json.loads((HERE/'COST_PANEL.json').read_text())['ids']);out={}
    for f in FAMILIES:
        rows=[json.loads(p.read_text()) for p in (HERE/'records'/f).glob('*.json')];assert len(rows)==2271 and all(r['complete'] for r in rows);assert {r['id'] for r in rows}==set(inputs);values={};labels={}
        for r in rows:
            assert r['input_sha256']==hashlib.sha256(json.dumps(inputs[r['id']],sort_keys=True).encode()).hexdigest()
            for a in ARMS:
                uid=mapping[f+'::'+a+'::'+r['id']];assert (HERE/'teacher/primary'/(uid+'.json')).exists();g=json.loads((HERE/'teacher/primary'/(uid+'.json')).read_text())['judge'];assert all(isinstance(g[k],bool) for k in KEYS);labels[r['id'],a]=[int(g[k]) for k in KEYS]
        for subset,ids in [('all',set(inputs))]+[(d,{qid for qid,r in inputs.items() if r['dataset']==d}) for d in sorted({r['dataset'] for r in inputs.values()})]:
            values[subset]={}
            for a in ARMS:
                counts=np.array([labels[qid,a] for qid in ids]).sum(0);values[subset][a]=dict(n=len(ids),counts=counts.tolist(),percentages=(100*counts/len(ids)).tolist(),avg3_percent=float(100*counts.mean()/len(ids)))
        costs=[r for r in rows if r['id'] in panel];assert len(costs)==100 and all(set(r['modes'])=={'joint','adaptive','reference','fusion','fusion1000'} and all(r['checks'].values()) for r in costs)
        timing={}
        from pathlib import Path
        from systems.b317_shared_adaptive_serving.report import intervals,source_components
        source_meta={qid:dict(candidate_pages=[dict(document_id=Path(p['path']).parent.name) for p in r['candidate_pages']],policy_chunks=[dict(document=Path(str(c['document'])).stem) for c in r['policy_chunks']]) for qid,r in inputs.items()}
        groups=source_components(costs,source_meta)
        hosts=[r['modes']['reference'].get('host',r['host']) for r in costs]
        assert all(len({v.get('host',r['host']) for v in r['modes'].values()})==1 for r in costs),'Paired timing window crossed hosts'
        for metric in ['gpu_seconds','wall_seconds']:
            mean={m:float(np.mean([r['modes'][m][metric] for r in costs])) for m in ['joint','adaptive','reference','fusion','fusion1000']}
            timing[metric]=dict(means=mean,paired_comparisons={m:dict(source_components=intervals(costs,metric,m,groups),hosts=intervals(costs,metric,m,hosts)) for m in ['reference','fusion','fusion1000','joint']},n=100)
        routes=Counter(r['modes']['adaptive']['route'] for r in rows);expanded=sum(r['modes']['adaptive']['refinement_executed'] for r in rows)
        paired={}
        for a in ['fusion','fusion1000','refined','b116_visual','visual_rag']:
            delta=np.array([labels[r['id'],'scope'] for r in rows])-np.array([labels[r['id'],a] for r in rows]);paired[a]=dict(strict_repairs=int((delta[:,0]>0).sum()),strict_harms=int((delta[:,0]<0).sum()),metric_net_counts=delta.sum(0).tolist())
        out[f]=dict(quality=values,timing_panel=timing,routes=dict(routes),planning_executed=expanded,paired=paired)
    atomic(HERE/'RESULTS.json',dict(models=out,full_suite_frozen=True,no_benchmark_fitting=True,not_an_untouched_benchmark=True,scope_input_shift_disclosed=True,no_energy_or_throughput_claim=True,quality_teacher_not_human_gold=True))
    lines=['# SCOPE: frozen full-benchmark evaluation','', 'SCOPE = Source-Conditioned Optional Planning and Exit. Every row uses the same frozen five page bitmaps and original-question top-five global BM25 chunks. Controller weights/thresholds are the verified pilot version, without benchmark fitting. Global text is a disclosed shift from the pilot scoped text. Native HF BF16 SDPA; thinking off.','', 'Strict / factual / complete are the unchanged anonymous offline Qwen3.5-27B rubric; Avg3 is their equal mean. This established suite has already been inspected in earlier research and is not described as a fresh untouched test.','']
    for f,r in out.items():
        lines+=['## '+f,'','| System | Strict | Factual | Complete | Avg3 |','|---|---:|---:|---:|---:|']
        for a,v in sorted(r['quality']['all'].items(),key=lambda item:item[1]['avg3_percent']):lines.append('| '+NAMES[a]+' | '+' | '.join('%.2f%%'%x for x in v['percentages']+[v['avg3_percent']])+' |')
        lines+=['','Planning executed on %d/2271 requests. Actual adaptive runtime includes prefix snapshots and all verifier suffixes/readouts. Paired always-planned timing uses the predeclared100-question panel; quality-only cached controls are never passed off as full-service timings.'%r['planning_executed'],'']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    table=ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/CURRENT_FULL_EVAL_TABLE.md';text=table.read_text();start='<!-- SCOPE FULL BENCHMARK START -->';end='<!-- SCOPE FULL BENCHMARK END -->';section=start+'\n\n'+'\n'.join(lines)+'\n\n'+end
    if start in text:text=text[:text.index(start)]+section+text[text.index(end)+len(end):]
    else:
        lead,rest=text.split('\n',1);text=lead+'\n\n'+section+'\n'+rest
    table.write_text(text)
    print(json.dumps({f:{a:v['avg3_percent'] for a,v in r['quality']['all'].items()} for f,r in out.items()}),flush=True)
if __name__=='__main__':main()
