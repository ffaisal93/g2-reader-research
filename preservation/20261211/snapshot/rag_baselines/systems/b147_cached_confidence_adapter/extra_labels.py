"""Grade only new exact calibration answers, reusing existing anonymous grades."""
import argparse,hashlib,json
from pathlib import Path
from systems.b138_state_aware_cascade.canonical import key
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b147_cached_confidence_adapter';BASE=HERE/'extra_primary'
def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def prepare():
    source=ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl';rows=[r for r in map(json.loads,source.read_text().splitlines()) if r['cascade_split']=='calibration'];refs={r['question_id']:r for r in map(json.loads,(ROOT/'experiments/b140_broad_coverage_controller/data/diagnostic.jsonl').read_text().splitlines())};requests={}
    (BASE/'records').mkdir(parents=True,exist_ok=True);(BASE/'judgments').mkdir(exist_ok=True)
    for family in ['q3','q35','gemma4_e4b']:
        for mode in ['direct','brief','text','reference_prefix']:
            for r in rows:
                path=HERE/'development'/family/mode/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');v=json.loads(path.read_text());uid=key(r['id'],v['answer']);assert uid==v['primary_uid'];requests[uid]={'question_id':uid,'question':r['question'],'reference_answer':refs[r['id']]['reference_answer'],'dataset':r['dataset']}
                record=BASE/'records'/(uid+'.json')
                if not record.exists():atomic(record,{'id':uid,'answer':v['answer'].strip()})
                dest=BASE/'judgments'/('anonymous__'+uid+'.json')
                if not dest.exists():
                    for folder in ['b146_cached_confidence_probe/primary/judgments','b144_primary_aligned_controller/primary/judgments']:
                        old=ROOT/'experiments'/folder/dest.name
                        if old.exists():dest.symlink_to(old);break
    ordered=[requests[k] for k in sorted(requests)];(BASE/'diagnostic.jsonl').write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in ordered));missing=[v['question_id'] for v in ordered if not (BASE/'judgments'/('anonymous__'+v['question_id']+'.json')).exists()];atomic(BASE/'MANIFEST.json',{'calibration_questions':86,'requests':len(ordered),'missing':missing,'training_or_evaluation_weights_updated':False,'new_confirmation_answers_or_labels_used':False,'rubric':'Unchanged primary correct/factual/complete rubric'});print(json.dumps({'requests':len(ordered),'missing':len(missing)}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--count-shard-missing',action='store_true');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=2);a=p.parse_args()
    if a.count_shard_missing:
        present={p.stem.removeprefix('anonymous__') for p in (BASE/'judgments').glob('anonymous__*.json')};rows=list(map(json.loads,(BASE/'diagnostic.jsonl').read_text().splitlines()));print(sum(r['question_id'] not in present for i,r in enumerate(rows) if i%a.num_shards==a.shard_index))
    else:prepare()
