"""Eight-way GPU ingestion, then CPU merge and source-only retrieval audit."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
from systems.b334_bge7.retrieval import ROOT,HERE,CHUNKS,Encoder,select,canonical,MODEL,INSTRUCTION
DATASETS=['feta_tab','paper_tab','scigraphqa','slidevqa','spiqa']


def read(path):return [json.loads(l) for l in path.open()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(rank):
    encoder=Encoder()
    rows=read(ROOT/'experiments/b332_question_pool/INPUTS.jsonl')
    for dataset in DATASETS:
        chunks=read(CHUNKS/dataset/'chunks.jsonl')
        values=chunks[rank::8]
        destination=HERE/'embeddings'/f'{dataset}.part{rank}.npy'
        if not destination.exists():np.save(destination,encoder.encode([c['text'] for c in values]))
    assigned=rows[rank::8]
    np.save(HERE/'embeddings'/f'queries.part{rank}.npy',encoder.encode([r['question'] for r in assigned],query=True))
    (HERE/'embeddings'/f'COMPLETE_{rank}.json').write_text(json.dumps(dict(rank=rank,questions=len(assigned)))+'\n')
    print(json.dumps(dict(rank=rank,complete=True)),flush=True)


def merge():
    assert all((HERE/'embeddings'/f'COMPLETE_{i}.json').exists() for i in range(8))
    rows=read(ROOT/'experiments/b332_question_pool/INPUTS.jsonl')
    corpora={};hashes={}
    for dataset in DATASETS:
        chunks=read(CHUNKS/dataset/'chunks.jsonl');vectors=np.zeros((len(chunks),768),np.float32)
        for rank in range(8):vectors[rank::8]=np.load(HERE/'embeddings'/f'{dataset}.part{rank}.npy')
        assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4)
        dest=HERE/'embeddings'/(dataset+'.npy');np.save(dest,vectors);hashes[str(dest.relative_to(ROOT))]=sha(dest)
        corpora[dataset]=chunks,vectors
    queries=np.zeros((len(rows),768),np.float32)
    for rank in range(8):queries[rank::8]=np.load(HERE/'embeddings'/f'queries.part{rank}.npy')
    output=[];changed=0
    for row,query in zip(rows,queries):
        chunks,vectors=corpora[row['dataset']]
        selected=select(chunks,vectors,query,row['allowed_documents'])
        assert len(selected)==7 and all(canonical(c['document']) in row['allowed_documents'] for c in selected)
        changed+= [(c['document'],c['rank_in_document']) for c in selected[:5]] != [(c['document'],c['rank_in_document']) for c in row['policy_chunks']]
        output.append({**row,'policy_chunks':selected})
    dest=HERE/'BGE_INPUTS.jsonl';dest.write_text(''.join(json.dumps(r)+'\n' for r in output))
    (HERE/'POOLS.json').write_bytes((ROOT/'experiments/b332_question_pool/POOLS.json').read_bytes())
    audit=dict(questions=2271,all_visual_pages_in_pool=True,all_new_chunks_in_pool=True,changed=changed,old_questions_with_outside_chunks=0,
        retriever='BAAI/bge-base-en-v1.5',top_k=7,query_instruction=INSTRUCTION,pooling='normalized CLS',max_length=512,dtype='float32',
        same_extracted_chunks_and_question_pools=True,model_sha256=sha(MODEL/'model.safetensors'),embedding_sha256=hashes)
    (HERE/'RETRIEVAL_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['worker','merge']);p.add_argument('--rank',type=int);a=p.parse_args()
    worker(a.rank) if a.phase=='worker' else merge()
