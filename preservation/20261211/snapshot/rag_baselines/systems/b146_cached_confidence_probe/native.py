"""Prepare fresh native PDFs, source-only text, and reference-free retrieval inputs."""
import argparse,concurrent.futures,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b146_cached_confidence_probe/native_confirmation'
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def write(p,values):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in values));t.replace(p)
def prepare():
    rows=read(HERE/'source_questions.jsonl');assert len(rows)==200
    downloads={r['document_id']:r for r in read(HERE/'PDF_DOWNLOADS.jsonl')};assert all(r['document_id'] in downloads for r in rows),'All reserved sources must exist before preparation; no outcome-based replacement'
    def record(r):
        doc=r['document_id'];path=HERE/'pdf'/(doc+'.pdf');v=subprocess.run(['pdfinfo',str(path)],capture_output=True,text=True,check=True);pages=int(next(l.split(':',1)[1] for l in v.stdout.splitlines() if l.startswith('Pages:')))
        return {'dataset':'all','document':doc,'document_id':doc,'family_id':r['id'],'pdf_path':str(path),'pdf_sha256':downloads[doc]['sha256'],'pages':pages}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:pdfs=list(pool.map(record,rows))
    loads=[0]*32
    for r in sorted(pdfs,key=lambda r:(-r['pages'],r['document'])):
        i=min(range(32),key=lambda k:loads[k]);r['render_shard']=i;loads[i]+=r['pages']
    write(HERE/'pdf_manifest.jsonl',pdfs);docs=sorted(r['document'] for r in pdfs)
    queries=[]
    for r in rows:
        others=sorted((d for d in docs if d!=r['document_id']),key=lambda d:hashlib.sha256(('native-pool-v1'+r['id']+d).encode()).hexdigest())[:9]
        pool=sorted([r['document_id'],*others],key=lambda d:hashlib.sha256(('native-pool-order-v1'+r['id']+d).encode()).hexdigest())
        queries.append({'question_id':r['id'],'dataset':'all','question':r['question'],'candidate_documents':pool})
    write(HERE/'retrieval_inputs.jsonl',queries)
    (HERE/'PREPARE.json').write_text(json.dumps({'papers':len(pdfs),'pages':sum(loads),'shards':32,'page_load_range':[min(loads),max(loads)],'visual_retriever':'unchanged ColQwen2-v0.1 late interaction; top5 from a deterministic ten-document pool (source plus nine hash-sampled distractors), like VisDoM candidate-document bundles; no gold pages','text':'PyPDF2, whole-document Tesseract fallback if any blank page, recursive3000/300 chunks; BM25 top5 across this source collection, same as the existing adaptation','qa_or_gold_evidence_in_index':False,'query_pool_rule_chosen_before_any_native_query_retrieval_or_student_answer':'10 documents, matching the scale of the official 3-18-document bundles; avoid an ambiguous generic question being searched over 200 unrelated papers'},indent=2)+'\n')
def extract(shard):
    sys.path.append(str(ROOT.parent/'envs/b75_text_pkgs'))
    from systems.b78_text_grounding.build_pdf_text_records import extract_one
    cache=HERE/'extraction';cache.mkdir(exist_ok=True)
    for r in read(HERE/'pdf_manifest.jsonl'):
        if r['render_shard']!=shard:continue
        try:_,counts=extract_one(r,cache,ROOT.parent/'envs/b75_tesseract/bin/tesseract',200)
        except UnicodeEncodeError:
            # Some native PDF fonts expose UTF-16 surrogate code points. Merge
            # valid pairs and replace isolated invalid code points; no QA data
            # or inferred characters enter the source text.
            from PyPDF2 import PdfReader
            pages=[(p.extract_text() or '').strip() for p in PdfReader(r['pdf_path']).pages];assert pages and all(pages)
            normalized=[p.encode('utf-16','surrogatepass').decode('utf-16','replace') for p in pages]
            record={k:r[k] for k in ['dataset','document_id','family_id','pdf_path','pdf_sha256']};record.update(text_method='pypdf2_embedded_text',pages=normalized,unicode_normalization='UTF-16 pair decoding; isolated invalid code points replaced with U+FFFD');dest=cache/(r['pdf_sha256']+'.json');tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(record,ensure_ascii=False)+'\n');tmp.replace(dest);counts={'pdf_pages':len(pages),'pypdf2_documents':1,'built_documents':1,'unicode_normalized_pages':sum(a!=b for a,b in zip(pages,normalized))}
        print(json.dumps({'document':r['document'],'counts':dict(counts)}),flush=True)
def finalize():
    sys.path.append(str(ROOT.parent/'envs/b75_text_pkgs'))
    from systems.b78_text_grounding.build_pdf_text_records import make_chunks
    rows=read(HERE/'pdf_manifest.jsonl');extracted={r['family_id']:json.loads((HERE/'extraction'/(r['pdf_sha256']+'.json')).read_text()) for r in rows};chunks=make_chunks(rows,extracted,3000,300);write(HERE/'corpus/all/chunks.jsonl',chunks)
    generation=[]
    for r in read(HERE/'source_questions.jsonl'):
        v=json.loads((HERE/'retrieval/records'/(r['id']+'.json')).read_text());assert v['question']==r['question'] and len(v['retrieval'])==5;pages=[{'id':'image_'+str(i),'path':p['image_path'],'sha256':hashlib.sha256(Path(p['image_path']).read_bytes()).hexdigest(),'document_id':p['document'],'page_index':p['page']} for i,p in enumerate(v['retrieval'],1)];generation.append({**r,'candidate_pages':pages})
    write(HERE/'generation.jsonl',generation);(HERE/'INGESTION_READY.json').write_text(json.dumps({'questions':len(generation),'chunks':len(chunks),'source_only_text':True,'actual_visual_top5_retrieval':True,'same_visual_pages_and_pixels_for_all_models_and_methods':True,'generation_sha256':hashlib.sha256((HERE/'generation.jsonl').read_bytes()).hexdigest(),'native_images_not_sft_renderings':True},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','extract','finalize']);p.add_argument('--shard',type=int);a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='extract':extract(a.shard)
    else:finalize()
