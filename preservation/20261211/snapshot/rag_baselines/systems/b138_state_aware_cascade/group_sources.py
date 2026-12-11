"""Deterministic source-group split; run after prepare and before any controller fitting."""
import collections,hashlib,itertools,json
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b138_state_aware_cascade'
def main():
    assert not (EXP/'frozen/READY.json').exists(),'Refuse to change a frozen experiment'
    rows=list(map(json.loads,(EXP/'data/questions.jsonl').read_text().splitlines()))
    source={r['id']:r for r in map(json.loads,(ROOT/'experiments/b99_balanced1500_eval/data/train.jsonl').read_text().splitlines())}
    parent={r['document_id']:r['document_id'] for r in rows}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    seen={}
    for r in rows:
        for pg in r['candidate_pages']:
            if pg['id'] not in source[r['id']]['relevant_page_ids']:continue
            h=pg['sha256']
            if h in seen:union(r['document_id'],seen[h])
            else:seen[h]=r['document_id']
    for r in rows:r['source_group_id']='source_'+hashlib.sha256(find(r['document_id']).encode()).hexdigest()[:24]
    old=sorted([r for r in rows if r['cascade_split']!='confirmation'],key=lambda r:r['id'])
    strata=[r['dataset']+'::'+r['planning_structure'] for r in old];groups=[r['source_group_id'] for r in old];cal=set()
    for fold,(_,indices) in enumerate(StratifiedGroupKFold(n_splits=7,shuffle=True,random_state=138).split(old,strata,groups)):
        if fold in [0,1]:cal.update(old[i]['id'] for i in indices)
    for r in old:r['cascade_split']='calibration' if r['id'] in cal else 'fit'
    lookup={r['id']:r for r in rows};generation=list(map(json.loads,(EXP/'data/generation.jsonl').read_text().splitlines()))
    for r in generation:
        for k in ['cascade_split','source_group_id']:r[k]=lookup[r['id']][k]
    for name,value in [('questions.jsonl',rows),('generation.jsonl',generation)]:
        path=EXP/'data'/name;temp=path.with_suffix('.tmp');temp.write_text(''.join(json.dumps(r)+'\n' for r in value));temp.replace(path)
    sets={s:{pg['sha256'] for r in rows if r['cascade_split']==s for pg in r['candidate_pages'] if pg['id'] in source[r['id']]['relevant_page_ids']} for s in ['fit','calibration','confirmation']}
    overlaps={a+' vs '+b:len(sets[a]&sets[b]) for a,b in itertools.combinations(sets,2)};assert not any(overlaps.values()),overlaps
    counts=dict(collections.Counter(r['cascade_split'] for r in rows));manifest=json.loads((EXP/'MANIFEST.json').read_text());manifest.update(counts);manifest['split_revision']='Document IDs OR shared relevant-image hashes, then StratifiedGroupKFold7 folds0/1 calibration, seed138; no outcome-based split choice';manifest['question_sha256']=hashlib.sha256((EXP/'data/questions.jsonl').read_bytes()).hexdigest()
    (EXP/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');(EXP/'SOURCE_OVERLAP_AUDIT.json').write_text(json.dumps({'relevant_image_hash_overlap':overlaps,'source_question_counts':counts,'method':manifest['split_revision']},indent=2)+'\n')
    print(json.dumps({'counts':counts,'overlaps':overlaps}))
if __name__=='__main__':main()
