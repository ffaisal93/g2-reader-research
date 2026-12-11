"""Blinded sensitivity check for every changed answer; never trains a head."""
import argparse, concurrent.futures, hashlib, json, re, time
from pathlib import Path
import numpy as np
import requests
from systems.b139_shared_prefix_controller.paired_audit import SYSTEM
from systems.b159_native_refinement_value.collect import SOURCE
from systems.b163_late_refinement_value.train import HERE
from systems.b156_native_source_clean_policy.native import read
FAMILIES=['q3','q35','gemma4_e4b']
SPLIT='calibration';BASE=HERE/'calibration_serving'
def configure(split):
    global SPLIT,BASE
    SPLIT=split;BASE=HERE/('calibration_serving' if split=='calibration' else 'confirmation')
KEYS=['correct','factually_correct','complete']

def prepare():
    out=BASE/'paired';(out/'judgments').mkdir(parents=True,exist_ok=True)
    refs={r['question_id']:r for r in read(SOURCE/'splits'/SPLIT/'diagnostic.jsonl')}
    jobs={};mapping=[]
    for family in FAMILIES:
        for path in sorted((BASE/'timing'/family).glob('*.json')):
            r=json.loads(path.read_text());a=r['always_reference']['answer'].strip();b=r['adaptive']['answer'].strip()
            m={'id':r['id'],'family':family,'identical':a==b}
            if a!=b:
                texts=sorted([a,b]);uid=hashlib.sha256(json.dumps([r['id'],texts],ensure_ascii=False).encode()).hexdigest()
                if int(uid[0],16)%2:texts=texts[::-1]
                jobs[uid]={'id':uid,'question':refs[r['id']]['question'],'reference':refs[r['id']]['reference_answer'],'A':texts[0],'B':texts[1]}
                m.update(pair_key=uid,fixed_slot='A' if a==texts[0] else 'B',controller_slot='A' if b==texts[0] else 'B')
            mapping.append(m)
    (out/'MAP.json').write_text(json.dumps(mapping,indent=2)+'\n')
    (out/'REQUESTS.jsonl').write_text(''.join(json.dumps(jobs[k],ensure_ascii=False)+'\n' for k in sorted(jobs)))
    missing=[k for k in jobs if not (out/'judgments'/(k+'.json')).exists()]
    (out/'MANIFEST.json').write_text(json.dumps({'pairs':len(mapping),'changed_pairs':len(jobs),'missing':missing,'all_changed_pairs_included':True,'training_allowed':False,'primary_grades_preserved':True,'system':SYSTEM},indent=2)+'\n')
    return jobs,missing

def run(endpoint,shard_index=0,num_shards=1):
    out=BASE/'paired'
    assert (out/'MANIFEST.json').exists(), 'Coordinator must freeze the common request bank before workers start'
    jobs={v['id']:v for v in read(out/'REQUESTS.jsonl')}
    missing=[k for k in jobs if not (out/'judgments'/(k+'.json')).exists() and int(k[:16],16)%num_shards==shard_index]
    def grade(uid):
        v=jobs[uid];payload={'model':'Qwen3.5-27B','temperature':0,'max_tokens':192,'chat_template_kwargs':{'enable_thinking':False},'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps({k:v[k] for k in ['question','reference','A','B']},ensure_ascii=False)}]}
        for attempt in range(4):
            try:
                r=requests.post(endpoint,json=payload,timeout=600);r.raise_for_status();raw=r.json()['choices'][0]['message']['content'];m=re.search(r'\{.*\}',raw,re.S);value=json.loads(m.group(0) if m else raw)
                assert all(type(value[s][k]) is bool for s in ['A','B'] for k in KEYS)
                for s in ['A','B']:
                    if not v[s].strip():value[s]={k:False for k in KEYS}
                path=out/'judgments'/(uid+'.json');tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps({'judge':value,'raw':raw,'blind':True})+'\n');tmp.replace(path);return
            except Exception:
                if attempt==3:raise
                time.sleep(2**attempt)
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
        for _ in pool.map(grade,missing):pass

def report():
    out=BASE/'paired';mapping=json.loads((out/'MAP.json').read_text());results={}
    for f in FAMILIES:
        rows=[r for r in mapping if r['family']==f];d=[]
        for r in rows:
            if r['identical']:d.append([0.,0.,0.]);continue
            v=json.loads((out/'judgments'/(r['pair_key']+'.json')).read_text())['judge'];d.append([float(v[r['controller_slot']][k])-float(v[r['fixed_slot']][k]) for k in KEYS])
        d=np.asarray(d);results[f]={'n':len(rows),'changed_answers':sum(not r['identical'] for r in rows),'delta_strict_factual_complete_pp':(100*d.mean(0)).tolist(),'metric_gains':(d>0).sum(0).tolist(),'metric_harms':(d<0).sum(0).tolist(),'point_quality_within_1pp':bool(np.all(100*d.mean(0)>=-1))}
    (out/'RESULTS.json').write_text(json.dumps({'models':results,'primary_results_unchanged':True,'all_changed_pairs_audited':True},indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',required=True,choices=['calibration']);p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--report',action='store_true');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=1);p.add_argument('--endpoint',default='http://127.0.0.1:8000/v1/chat/completions');a=p.parse_args()
    configure(a.split)
    if a.prepare:jobs,missing=prepare();print(json.dumps({'changed_pairs':len(jobs),'missing':len(missing)}))
    if a.run:run(a.endpoint,a.shard_index,a.num_shards)
    if a.report:report()
