"""Freeze allowed pools and corrected input evidence without reading answers."""
import json
from collections import Counter
from pathlib import Path
from systems.b332_question_pool.retrieval import Corpus, official_pools, canonical

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'experiments/b332_question_pool'


def signature(chunks):
    return [(canonical(c['document']), c['rank_in_document']) for c in chunks]


def corrected_inputs(rows):
    pools = official_pools()
    target = HERE / 'INPUTS.jsonl'
    if target.exists():
        corrected = [json.loads(line) for line in target.open()]
        assert len(corrected) == len(rows)
        for old, new in zip(rows, corrected):
            assert old['id'] == new['id'] and old['question'] == new['question']
            assert old['candidate_pages'] == new['candidate_pages']
            assert new['allowed_documents'] == pools[old['id']]['documents']
            assert all(canonical(c['document']) in new['allowed_documents'] for c in new['policy_chunks'])
        return corrected
    corpora = {d: Corpus(d) for d in {r['dataset'] for r in rows}}
    corrected, audit = [], []
    for row in rows:
        pool = pools[row['id']]
        assert pool['question'].strip() == row['question'].strip(), row['id']
        assert pool['dataset'] == row['dataset']
        allowed = pool['documents']
        visual_documents = {Path(p['path']).parent.name for p in row['candidate_pages']}
        assert visual_documents <= set(allowed), (row['id'], visual_documents - set(allowed))
        index = corpora[row['dataset']].for_pool(allowed)
        chunks = index.retrieve(row['question'])
        assert len(chunks) == 5
        assert all(canonical(c['document']) in allowed for c in chunks)
        corrected.append({**row, 'allowed_documents': allowed, 'policy_chunks': chunks})
        audit.append(dict(id=row['id'], dataset=row['dataset'], documents=len(allowed),
            allowed_chunks=len(index.chunks), old_outside=sum(canonical(c['document']) not in allowed for c in row['policy_chunks']),
            changed=signature(row['policy_chunks']) != signature(chunks)))
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / 'POOLS.json').write_text(json.dumps({r['id']:dict(dataset=r['dataset'],documents=r['allowed_documents']) for r in corrected}, indent=2)+'\n')
    summary = dict(questions=len(rows), all_visual_pages_in_pool=True, all_new_chunks_in_pool=True,
        changed=sum(r['changed'] for r in audit), old_questions_with_outside_chunks=sum(r['old_outside'] > 0 for r in audit),
        document_count_distribution=dict(sorted(Counter(r['documents'] for r in audit).items())),
        by_dataset={d:dict(n=sum(r['dataset']==d for r in audit), changed=sum(r['changed'] for r in audit if r['dataset']==d),
            old_questions_with_outside_chunks=sum(r['old_outside']>0 for r in audit if r['dataset']==d)) for d in corpora},
        stats='BM25 statistics recomputed within allowed pool; original whitespace tokenizer, constants, chunks and stable corpus order retained.',
        records=audit)
    (HERE / 'RETRIEVAL_AUDIT.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='records'}),flush=True)
    return corrected
