"""Primary training labels for exact candidate answers; no evaluation records."""
import hashlib,json
from pathlib import Path
from systems.b138_state_aware_cascade.canonical import key
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines')
def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
HERE=ROOT/'experiments/b146_cached_confidence_probe'
FAMILIES=['q3','q35','gemma4_e4b']
def main():
    rows=list(map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()))
    base=HERE/'primary'
    if (base/'MAP.json').exists() and (base/'MANIFEST.json').exists() and (base/'diagnostic.jsonl').exists():
        mapping=json.loads((base/'MAP.json').read_text());ids={r['id'] for r in rows}
        assert set(mapping)==set(FAMILIES) and all(set(mapping[f])==ids and all(set(m)=={'direct','text','reference_prefix'} for m in mapping[f].values()) for f in FAMILIES)
        requests={uid for f in mapping.values() for r in f.values() for uid in r.values()};present={p.stem.removeprefix('anonymous__') for p in (base/'judgments').glob('anonymous__*.json')};manifest=json.loads((base/'MANIFEST.json').read_text());assert manifest['candidate_pairs']==len(requests) and manifest['training_questions']==len(rows);manifest['missing']=sorted(requests-present);manifest['reuse_prepared_requests_without_rewriting']=True;atomic(base/'MANIFEST.json',manifest);print(json.dumps({'candidate_pairs':len(requests),'missing':len(manifest['missing']),'prepared_requests_reused':True}),flush=True);return
    refs={r['question_id']:r for r in map(json.loads,(ROOT/'experiments/b140_broad_coverage_controller/data/diagnostic.jsonl').read_text().splitlines())}
    (base/'records').mkdir(parents=True,exist_ok=True);(base/'judgments').mkdir(exist_ok=True);jobs={};mapping={}
    caches=[ROOT/'experiments/b144_primary_aligned_controller/primary/judgments',ROOT/'experiments/b139_shared_prefix_controller/canonical/judgments']
    for family in FAMILIES:
        mapping[family]={}
        for r in rows:
            mapping[family][r['id']]={}
            for mode in ['direct','text','reference_prefix']:
                stem=hashlib.sha256(r['id'].encode()).hexdigest();v=json.loads((HERE/'development'/family/mode/(stem+'.json')).read_text());assert v['id']==r['id'] and v['cascade_split']==r['cascade_split']
                uid=key(r['id'],v['answer']);mapping[family][r['id']][mode]=uid;ref=refs[r['id']]
                jobs[uid]={'question_id':uid,'question':r['question'],'reference_answer':ref['reference_answer'],'dataset':r['dataset']}
                atomic(base/'records'/(uid+'.json'),{'id':uid,'answer':v['answer'].strip()});dest=base/'judgments'/('anonymous__'+uid+'.json')
                if not dest.exists():
                    for cache in caches:
                        prior=cache/dest.name
                        if prior.exists():dest.symlink_to(prior);break
    (base/'diagnostic.jsonl').write_text(''.join(json.dumps(jobs[k],ensure_ascii=False)+'\n' for k in sorted(jobs)));atomic(base/'MAP.json',mapping)
    missing=[k for k in jobs if not (base/'judgments'/('anonymous__'+k+'.json')).exists()]
    atomic(base/'MANIFEST.json',{'training_questions':len(rows),'fit':sum(r['cascade_split']=='fit' for r in rows),'calibration':sum(r['cascade_split']=='calibration' for r in rows),'candidate_pairs':len(jobs),'missing':missing,'evaluation_records_used':False,'rubric':'unchanged primary rubric, same as full-reference training grades'})
    print(json.dumps({'candidate_pairs':len(jobs),'missing':len(missing)}),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--count-shard-missing',action='store_true');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=4);a=p.parse_args()
    if a.count_shard_missing:
        base=HERE/'primary';present={p.stem.removeprefix('anonymous__') for p in (base/'judgments').glob('anonymous__*.json')};sources=list(map(json.loads,(base/'diagnostic.jsonl').read_text().splitlines()));print(sum(r['question_id'] not in present for i,r in enumerate(sources) if i%a.num_shards==a.shard_index))
    else:main()
