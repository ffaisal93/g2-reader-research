"""Source-only ingestion with independent FIT/calibration/confirmation corpora."""
import argparse, concurrent.futures, hashlib, json, subprocess, sys
from pathlib import Path
from systems.b156_native_source_clean_policy.reserve import ROOT, HERE

def read(p):
    # JSON Lines separates records with physical newlines. str.splitlines()
    # also splits valid U+0085/U+2028/U+2029 characters inside JSON strings.
    with p.open() as stream:
        return [json.loads(s) for s in stream if s.strip()]

def write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
    tmp.replace(p)

def atomic(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(value, indent=2)+'\n'); tmp.replace(p)

def prepare(group):
    splits = ['fit', 'calibration'] if group == 'development' else ['confirmation']
    ready = HERE/('DEVELOPMENT_DOWNLOAD_READY.json' if group == 'development' else 'CONFIRMATION_DOWNLOAD_READY.json')
    assert ready.exists(), ready
    rows = [r for s in splits for r in read(HERE/'splits'/s/'source_questions.jsonl')]
    docs = {}
    for r in rows:
        d = r['document_id']
        if d in docs: assert docs[d]['cascade_split'] == r['cascade_split']
        docs[d] = r
    downloads = {r['document_id']: r for r in read(HERE/'PDF_DOWNLOADS.jsonl')}
    hash_splits = {}
    for meta in downloads.values():
        previous = hash_splits.setdefault(meta['sha256'], meta['split'])
        assert previous == meta['split'], ('Identical source PDF bytes across splits', meta['document_id'])
    def one(d):
        r = docs[d]; meta = downloads[d]; path = HERE/'pdf'/(d+'.pdf')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['sha256']
        result = subprocess.run(['pdfinfo', str(path)], capture_output=True, text=True, check=True)
        n = int(next(l.split(':',1)[1] for l in result.stdout.splitlines() if l.startswith('Pages:')))
        assert n > 0
        return dict(dataset='all', document=d, document_id=d, family_id='native-source::'+d,
                    pdf_path=str(path), pdf_sha256=meta['sha256'], pages=n,
                    source_split=r['cascade_split'], pdf_identifier=meta['pdf_identifier'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        manifest = list(pool.map(one, sorted(docs)))
    for r in manifest:
        r['uncached_pages']=sum(not (HERE/'embeddings/all'/r['document']/('page_%04d.pt'%i)).exists() for i in range(r['pages']))
    remaining=sum(r['uncached_pages'] for r in manifest)
    shards = 8 if remaining<=1200 else 16 if remaining<=2400 else 32
    loads = [0]*shards;pending_loads=[0]*shards
    for r in sorted(manifest, key=lambda r:(-r['uncached_pages'],-r['pages'],r['document'])):
        i = min(range(shards), key=lambda k:(pending_loads[k],loads[k]));r['render_shard']=i;loads[i]+=r['pages'];pending_loads[i]+=r['uncached_pages']
    dest = HERE/'ingestion'/group
    write(dest/'pdf_manifest.jsonl', manifest)
    for split in splits:
        subset = [r for r in manifest if r['source_split'] == split]
        folder = HERE/'splits'/split
        write(folder/'pdf_manifest.jsonl', subset)
        candidates = sorted(r['document'] for r in subset)
        queries = []
        for r in read(folder/'source_questions.jsonl'):
            others = sorted((d for d in candidates if d != r['document_id']),
                key=lambda d:hashlib.sha256(('native-pool-v1'+r['id']+d).encode()).hexdigest())[:9]
            pool = sorted([r['document_id'], *others],
                key=lambda d:hashlib.sha256(('native-pool-order-v1'+r['id']+d).encode()).hexdigest())
            assert len(pool) == 10
            queries.append(dict(question_id=r['id'], dataset='all', question=r['question'], candidate_documents=pool))
        write(folder/'retrieval_inputs.jsonl', queries)
    atomic(dest/'PREPARE.json', dict(papers=len(manifest), pages=sum(loads), shards=shards,
        page_load_range=[min(loads),max(loads)],uncached_pages=remaining,pending_load_range=[min(pending_loads),max(pending_loads)],source_only=True, document_deduplication=True,
        separate_split_candidate_pools=True, gold_evidence_pages_used=False,
        pool_rule='Source plus nine hash-sampled same-split distractors; never gold evidence pages'))
    print(json.dumps(dict(group=group, papers=len(manifest), pages=sum(loads), shards=shards)), flush=True)

def extract(group, shard):
    sys.path.append(str(ROOT.parent/'envs/b75_text_pkgs'))
    from systems.b78_text_grounding.build_pdf_text_records import extract_one
    for r in read(HERE/'ingestion'/group/'pdf_manifest.jsonl'):
        if r['render_shard'] != shard: continue
        cache = HERE/'extraction'/r['document']; cache.mkdir(parents=True, exist_ok=True)
        try:
            _, counts = extract_one(r, cache, ROOT.parent/'envs/b75_tesseract/bin/tesseract', 200)
        except UnicodeEncodeError:
            from PyPDF2 import PdfReader
            pages = [(p.extract_text() or '').strip() for p in PdfReader(r['pdf_path']).pages]
            assert pages and all(pages)
            normalized = [p.encode('utf-16','surrogatepass').decode('utf-16','replace') for p in pages]
            value = {k:r[k] for k in ['dataset','document_id','family_id','pdf_path','pdf_sha256']}
            value.update(text_method='pypdf2_embedded_text', pages=normalized,
                unicode_normalization='UTF-16 pair decoding; isolated invalid points replaced')
            atomic(cache/(r['pdf_sha256']+'.json'), value)
            counts = dict(pdf_pages=len(pages), unicode_normalized_pages=sum(a!=b for a,b in zip(pages,normalized)))
        print(json.dumps(dict(document=r['document'], counts=dict(counts))), flush=True)

def corpus(split):
    sys.path.append(str(ROOT.parent/'envs/b75_text_pkgs'))
    from systems.b78_text_grounding.build_pdf_text_records import make_chunks
    folder = HERE/'splits'/split; rows = read(folder/'pdf_manifest.jsonl')
    extracted = {r['family_id']:json.loads((HERE/'extraction'/r['document']/(r['pdf_sha256']+'.json')).read_text()) for r in rows}
    assert all(len(extracted[r['family_id']]['pages'])==r['pages'] for r in rows), 'Text/render page-count mismatch'
    chunks = make_chunks(rows, extracted, 3000, 300)
    assert {c['document_id'] for c in chunks} == {r['document'] for r in rows}
    write(folder/'corpus/all/chunks.jsonl', chunks)
    return chunks

def retrieve_chunks(index, query, allowed=None):
    import numpy as np
    scores = np.zeros(len(index.chunks), dtype=np.float64)
    for word in query.split():
        for i,freq in index.postings.get(word,()):
            scores[i] += index.idf[word]*freq*2.5/(freq+index.norm[i])
    ids = [i for i,c in enumerate(index.chunks) if allowed is None or c['document_id'] in allowed]
    order = sorted(ids, key=lambda i:(-scores[i],i))[:5]
    return [dict(index.chunks[i], rank=rank, score=float(scores[i])) for rank,i in enumerate(order,1)]

def finalize(split):
    from systems.b125_b108_all_b47 import run as bm
    folder = HERE/'splits'/split; chunks = corpus(split)
    bm.CHUNKS = folder/'corpus'; index = bm.BM25('all'); generation=[]
    for r in read(folder/'source_questions.jsonl'):
        v = json.loads((folder/'retrieval/records'/(r['id']+'.json')).read_text())
        assert v['question'] == r['question'] and len(v['retrieval']) == 5
        pages = [dict(id='image_'+str(i), path=p['image_path'],
            sha256=hashlib.sha256(Path(p['image_path']).read_bytes()).hexdigest(),
            document_id=p['document'], page_index=p['page']) for i,p in enumerate(v['retrieval'],1)]
        retrieved_docs = {p['document_id'] for p in pages}
        policy_chunks = retrieve_chunks(index, r['question'], retrieved_docs)
        assert policy_chunks and all(c['document_id'] in retrieved_docs for c in policy_chunks)
        generation.append(dict(r, candidate_pages=pages,
            original_chunks=retrieve_chunks(index,r['question']), policy_chunks=policy_chunks,
            policy_chunk_source='BM25 question query restricted to visual-retrieved document IDs; target ID never used'))
    write(folder/'generation.jsonl', generation)
    atomic(folder/'INGESTION_READY.json', dict(questions=len(generation), chunks=len(chunks),
        source_only_text=True, actual_visual_top5_retrieval=True, no_gold_in_policy_features=True,
        same_pages_pixels_across_models_methods=True,
        generation_sha256=hashlib.sha256((folder/'generation.jsonl').read_bytes()).hexdigest()))

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','extract','finalize','corpus'])
    p.add_argument('--group',choices=['development','confirmation','prefetch']);p.add_argument('--split',choices=['fit','calibration','confirmation']);p.add_argument('--shard',type=int)
    a=p.parse_args()
    if a.phase=='prepare': prepare(a.group)
    elif a.phase=='extract': extract(a.group,a.shard)
    elif a.phase=='corpus': corpus(a.split)
    else: finalize(a.split)
