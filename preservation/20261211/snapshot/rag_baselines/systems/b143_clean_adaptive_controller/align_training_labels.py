"""Audit training labels under the exact frozen primary evaluation rubric."""
import hashlib,json
from pathlib import Path
from systems.b138_state_aware_cascade.canonical import key
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines')
def main():
    exp=ROOT/'experiments/b144_primary_aligned_controller';data=ROOT/'experiments/b140_broad_coverage_controller';old=ROOT/'experiments/b139_shared_prefix_controller';clean=ROOT/'experiments/b143_clean_adaptive_controller'
    rows=list(map(json.loads,(clean/'CLEAN_GENERATION.jsonl').read_text().splitlines()));refs={r['question_id']:r for r in map(json.loads,(data/'data/diagnostic.jsonl').read_text().splitlines())};dest=exp/'primary';(dest/'records').mkdir(parents=True,exist_ok=True);(dest/'judgments').mkdir(exist_ok=True);requests={};mapping={}
    for f in ['q3','q35','gemma4_e4b']:
        mapping[f]={}
        for r in rows:
            value=json.loads((data/'evaluation'/f/'records'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text());m={}
            for name in ['first','full']:
                text=value[name+'_answer'];uid=key(r['id'],text);m[name]=uid;requests[uid]={'question_id':uid,'question':r['question'],'reference_answer':refs[r['id']]['reference_answer'],'dataset':r['dataset']};(dest/'records'/(uid+'.json')).write_text(json.dumps({'id':uid,'answer':text.strip()},ensure_ascii=False)+'\n');path=dest/'judgments'/('anonymous__'+uid+'.json');prior=old/'canonical/judgments'/path.name
                if prior.exists() and not path.exists():path.symlink_to(prior)
            mapping[f][r['id']]=m
    (dest/'MAP.json').write_text(json.dumps(mapping,indent=2)+'\n');(dest/'diagnostic.jsonl').write_text(''.join(json.dumps(requests[k],ensure_ascii=False)+'\n' for k in sorted(requests)));missing=[k for k in requests if not (dest/'judgments'/('anonymous__'+k+'.json')).exists()]
    value={'questions':len(rows),'unique_question_answer_pairs':len(requests),'cached':len(requests)-len(missing),'missing':missing,'rubric_source':'experiments/b83_qwen35_2b_live_router/scripts/judge.py','rubric_code_sha256':hashlib.sha256((ROOT/'experiments/b83_qwen35_2b_live_router/scripts/judge.py').read_bytes()).hexdigest(),'reserved_transfer_labels_used_for_training':False,'training_question_ids_sha256':hashlib.sha256(json.dumps(sorted(r['id'] for r in rows)).encode()).hexdigest()};(dest/'MANIFEST.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps({k:v for k,v in value.items() if k!='missing'}|{'missing':len(missing)}))
if __name__=='__main__':main()
