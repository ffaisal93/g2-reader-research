"""Report actual conditional execution, retaining failures rather than pruning."""
import argparse
import hashlib
import json
from collections import defaultdict

import numpy as np

from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b292_trained_source_critic.data import HERE as CRITIC
from systems.b293_late_source_comparison.run import HERE
from systems.b285_extraction_conditioned_router.run import source_groups


def main(family):
    split=json.loads((CRITIC/'CALIBRATION_SPLIT.json').read_text())
    inputs=[r for r in read(CRITIC/'data'/(family+'.jsonl')) if r['id'] in split['check_ids']]
    group_ids=dict(zip([r['id'] for r in inputs],source_groups(inputs)))
    expected={r['id']:r for r in read(HERE/'decisions'/(family+'.jsonl')) if r['subset']=='check'}
    values=[];checks={};routes=defaultdict(int)
    for row in inputs:
        stem=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';p=HERE/'serving'/family/stem
        if not p.exists():continue
        v=json.loads(p.read_text());old=json.loads((ROOT/'experiments/b288_full_reference_controls/records'/family/stem).read_text())
        stages={x['stage']:x['answer'] for x in v['modes']['reference']['trace']}
        c=dict(v['checks']);c['all_reference_planning_bytes']=all(stages[k]==old['stages'][k]['answer'] for k in ['search','locate','ground','solve'])
        c['reference_joint_bytes']=stages['joint']==row['answers']['joint']
        a=v['modes']['adaptive'];e=expected[row['id']]
        c.update(offline_answer=a['answer']==e['selected_answer'],offline_route=a['route']==e['route'],offline_refinement=a['refinement_executed']==e['refinement_executed'])
        checks[row['id']]=c;routes[str(a['route'])]+=1;values.append((row,v))
    def interval(key,unit):
        groups=defaultdict(list)
        for i,(r,v) in enumerate(values):groups[str(group_ids[r['id']]) if unit=='source' else v['host']].append(i)
        blocks=list(groups.values());rng=np.random.default_rng(293);savings=[]
        for _ in range(4000):
            ids=[i for k in rng.integers(len(blocks),size=len(blocks)) for i in blocks[k]]
            b=sum(values[i][1]['modes']['reference'][key] for i in ids);a=sum(values[i][1]['modes']['adaptive'][key] for i in ids)
            savings.append(100*(1-a/b))
        return dict(groups=len(blocks),percentile95=np.quantile(savings,[.025,.975]).tolist(),unit=unit)
    cost={}
    if values:
        for key in ['gpu_seconds','wall_seconds']:
            b=float(np.mean([v['modes']['reference'][key] for _,v in values]));a=float(np.mean([v['modes']['adaptive'][key] for _,v in values]))
            cost[key]=dict(reference_mean=b,adaptive_mean=a,saving_percent=100*(1-a/b),source_bootstrap=interval(key,'source'),host_bootstrap=interval(key,'host'))
    result=dict(family=family,n=len(values),expected=64,all_checks=all(all(c.values()) for c in checks.values()),checks=checks,cost=cost,routes=dict(routes),refinements=sum(v['modes']['adaptive']['refinement_executed'] for _,v in values),complete=len(values)==64,scope='Actual warm two-resident-reader development execution, all invocation costs included. Not energy, provisioned GPU time, continuous-batching throughput, independent confirmation or full-benchmark success.')
    atomic(HERE/('SERVING_'+family+'.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k!='checks'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);main(p.parse_args().family)
