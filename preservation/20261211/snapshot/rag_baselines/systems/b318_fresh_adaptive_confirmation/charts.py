"""Same original-image Tesseract/BM25 protocol as the human TRAIN curriculum."""
import concurrent.futures,hashlib,json,os,subprocess
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic,retrieve_chunks
from systems.b318_fresh_adaptive_confirmation.reserve import HERE
def main():
    rows=read(HERE/'charts/human_sources.jsonl');assert len(rows)==16
    def one(r):
        image=r['image'];assert hashlib.sha256(open(image['path'],'rb').read()).hexdigest()==image['sha256'];dest=HERE/'charts/ocr'/(image['sha256']+'.json')
        if dest.exists():return json.loads(dest.read_text())
        text=subprocess.check_output([str(ROOT.parent/'envs/b75_tesseract/bin/tesseract'),image['path'],'stdout'],text=True,stderr=subprocess.DEVNULL,env={**os.environ,'OMP_THREAD_LIMIT':'1','TESSDATA_PREFIX':str(ROOT.parent/'envs/b75_tesseract/share/tessdata')})
        v=dict(document_id='chart::'+image['sha256'],document='chart::'+image['sha256'],text=text.strip(),image_path=image['path'],sha256=image['sha256'],text_method='tesseract_training_chart_image');atomic(dest,v);return v
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:documents=list(pool.map(one,rows))
    chunks=[]
    for d in documents:
        for start in range(0,max(1,len(d['text'])),2700):chunks.append(dict(document_id=d['document_id'],document=d['document_id'],chunk_id=d['document_id']+'::chunk-'+str(start//2700),rank_in_document=start//2700,text=d['text'][start:start+3000],text_method=d['text_method']))
    write(HERE/'charts/corpus/all/chunks.jsonl',chunks)
    from systems.b125_b108_all_b47 import run as bm
    bm.CHUNKS=HERE/'charts/corpus';index=bm.BM25('all');generation=[]
    for r in rows:
        im=r['image'];doc='chart::'+im['sha256'];pages=[dict(id='image_1',path=im['path'],sha256=im['sha256'],document_id=doc,page_index=0)]
        generation.append(dict(id=r['id'],source_group_id=doc,document_id=doc,dataset='chartqa_human_train',stratum='figure_or_table',reference_origin=r['reference_origin'],public_split='train',sampling_bucket=r['sampling_bucket'],question=r['question'],candidate_pages=pages,original_chunks=retrieve_chunks(index,r['question']),policy_chunks=retrieve_chunks(index,r['question'],{doc}),cascade_split='confirmation'))
    write(HERE/'charts/generation.jsonl',generation);atomic(HERE/'charts/INPUT_PROTOCOL.json',dict(questions=16,known_region_chart_curriculum=True,distractors=0,actual_source_image_ocr_only=True,no_underlying_csv_or_reference_in_student_input=True,not_a_retrieval_benchmark=True,same_input_recipe_as_training_charts=True))
if __name__=='__main__':main()
