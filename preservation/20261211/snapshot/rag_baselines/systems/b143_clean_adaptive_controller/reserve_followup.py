"""Reserve all remaining four-domain natural sources using metadata, never outcomes."""
import collections,concurrent.futures,hashlib,json,re,urllib.parse
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b144_primary_aligned_controller'
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def norm(s):
    s=urllib.parse.unquote(str(s)).lower();m=re.search(r'\d{4}\.\d{4,5}',s)
    return m.group() if m else ' '.join(re.sub(r'\.pdf$','',s.split('/wiki/')[-1].split('#')[0].rsplit('/',1)[-1]).replace('_',' ').split())
def main():
    dest=EXP/'data/test'
    if (dest/'MANIFEST.json').exists():raise RuntimeError('Reservation already frozen')
    inventory=json.loads((ROOT/'experiments/b143_clean_adaptive_controller/FOLLOWUP_SOURCE_INVENTORY.json').read_text());selected={r['family_id'] for r in inventory['sources'] if r['dataset']!='slidevqa'}
    raw=read(ROOT/'sft_1000_v2/manifest.jsonl');accepted={}
    for split in ['train','validation']:
        for r in read(ROOT/f'b75_qwen3vl32b_evidence_teacher_v1/sft_final_audited/{split}.jsonl'):accepted[r['family_id']]=[c['image'] for m in r['messages'] if m['role']=='user' for c in m['content'] if c['type']=='image']
    prior=read(ROOT/'experiments/b139_shared_prefix_controller/data/questions.jsonl')+read(ROOT/'experiments/b139_shared_prefix_controller/natural_transfer/generation.jsonl')+read(ROOT/'experiments/b140_broad_coverage_controller/data/generation.jsonl');forbidden={p['sha256'] for r in prior for p in r['candidate_pages']};paths=sorted({p for v in accepted.values() for p in v})
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:hashes=dict(pool.map(lambda p:(p,hashlib.sha256(Path(p).read_bytes()).hexdigest()),paths))
    pools=collections.defaultdict(dict)
    for r in raw:
        if r['family_id'] not in selected:continue
        for i in r['relevant_positions']:
            path=accepted[r['family_id']][i];sha=hashes[path];assert sha not in forbidden;pools[r['dataset']][sha]=path
    generation=[];diagnostic=[]
    for r in sorted([r for r in raw if r['family_id'] in selected],key=lambda r:r['family_id']):
        pages=[];used=set();pool=pools[r['dataset']]
        assert len(pool)>=5
        for i,path in enumerate(accepted[r['family_id']]):
            sha=hashes[path]
            # Pool consists only of relevant pages of the remaining held-out sources.
            # Reuse an original distractor only when it belongs to that same held-out pool.
            if sha not in pool or (sha in used and i not in r['relevant_positions']):
                assert i not in r['relevant_positions']
                sha=min((h for h in pool if h not in used),key=lambda h:hashlib.sha256((r['family_id']+str(i)+h).encode()).hexdigest());path=pool[sha]
            used.add(sha);pages.append({'id':f'image_{i+1}','path':path,'sha256':sha})
        uid='fresh_'+hashlib.sha256(r['family_id'].encode()).hexdigest()[:24]
        generation.append({'id':uid,'question':r['question'],'dataset':r['dataset'],'document_id':r['document_id'],'source_group_id':'fresh_source_'+hashlib.sha256(norm(r['document_id']).encode()).hexdigest()[:24],'candidate_pages':pages})
        diagnostic.append({'question_id':uid,'question':r['question'],'dataset':r['dataset'],'reference_answer':r['answer'],'family_id':r['family_id']})
    assert len(generation)==81
    dest.mkdir(parents=True,exist_ok=True)
    for name,values in [('generation.jsonl',generation),('diagnostic.jsonl',diagnostic)]: (dest/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in values))
    value={'questions':len(generation),'domains':dict(collections.Counter(r['dataset'] for r in generation)),'generation_sha256':hashlib.sha256((dest/'generation.jsonl').read_bytes()).hexdigest(),'test_outcomes_generated_or_inspected':False,'all_supplied_hash_overlap_any_prior_input':len({p['sha256'] for r in generation for p in r['candidate_pages']} & forbidden),'selection':'all remaining original-source groups in four domains; metadata and pixel hashes only; single remaining SlideVQA source excluded for inadequate domain coverage','distractors':'same-domain held-out pool, original relevant pages and positions preserved','unlabeled_retrieval_corpus':'unchanged shared source-pixel OCR corpus; no reference answers or evidence annotations indexed','scope':'rendered training-source assets, not the official full benchmark'}
    assert value['all_supplied_hash_overlap_any_prior_input']==0
    (dest/'MANIFEST.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
if __name__=='__main__':main()
