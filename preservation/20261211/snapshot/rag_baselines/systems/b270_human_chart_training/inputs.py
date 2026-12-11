"""Known-region TRAIN curriculum: the original chart.

This is not a retrieval benchmark and never supplies a gold table as model text.
"""
import concurrent.futures, hashlib, json, os, subprocess
from pathlib import Path
from systems.b270_human_chart_training.prepare import HERE
from systems.b156_native_source_clean_policy.native import ROOT, read, write, atomic, retrieve_chunks

def main():
    rows=read(HERE/'data/human_train_sources.jsonl')
    def ocr(r):
        sha=r['image']['sha256'];dest=HERE/'ocr'/(sha+'.json')
        if dest.exists():return json.loads(dest.read_text())
        text=subprocess.check_output([str(ROOT.parent/'envs/b75_tesseract/bin/tesseract'),r['image']['path'],'stdout'],text=True,stderr=subprocess.DEVNULL,env={**os.environ,'OMP_THREAD_LIMIT':'1','TESSDATA_PREFIX':str(ROOT.parent/'envs/b75_tesseract/share/tessdata')})
        value=dict(document_id='chart::'+sha,document='chart::'+sha,text=text.strip(),image_path=r['image']['path'],sha256=sha,text_method='tesseract_training_chart_image');atomic(dest,value);return value
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:documents=list(pool.map(ocr,rows))
    chunks=[]
    for d in documents:
        for start in range(0,max(1,len(d['text'])),2700):chunks.append(dict(document_id=d['document_id'],document=d['document_id'],chunk_id=d['document_id']+'::chunk-'+str(start//2700),rank_in_document=start//2700,text=d['text'][start:start+3000],text_method=d['text_method']))
    write(HERE/'splits/fit/corpus/all/chunks.jsonl',chunks)
    from systems.b125_b108_all_b47 import run as bm
    bm.CHUNKS=HERE/'splits/fit/corpus';index=bm.BM25('all');bysha={d['sha256']:d for d in documents};generation=[];diagnostic=[];positions=[]
    for row in rows:
        target=row['image']['sha256'];ordered=[target];positions.append(0)
        pages=[dict(id='image_'+str(i+1),path=bysha[s]['image_path'],sha256=s,document_id=bysha[s]['document_id'],page_index=0) for i,s in enumerate(ordered)];allowed={p['document_id'] for p in pages}
        generation.append(dict(id=row['id'],source_group_id='chart::'+target,document_id='chart::'+target,dataset='chartqa_human_train',stratum='figure_or_table',reference_origin=row['reference_origin'],sampling_bucket=row['sampling_bucket'],question=row['question'],candidate_pages=pages,original_chunks=retrieve_chunks(index,row['question']),policy_chunks=retrieve_chunks(index,row['question'],allowed),cascade_split='fit'))
        diagnostic.append(dict(question_id=row['id'],question=row['question'],reference_answer=row['reference_answer']))
    write(HERE/'splits/fit/generation.jsonl',generation);write(HERE/'splits/fit/diagnostic.jsonl',diagnostic)
    atomic(HERE/'INPUT_PROTOCOL.json',dict(purpose='Auxiliary source-verification TRAIN curriculum only; not a scored retrieval experiment or a new evaluation set.',questions=128,source_chart_always_in_input=True,distractors=0,known_region_training=True,reason='Human ChartQA questions often say this chart without a title; adding unrelated charts would make the trusted answer ambiguous. Native VALUE-task training and evaluation retain their original real top-five retrieval.',no_gold_reference_or_csv_in_student_inputs=True,student_text='Tesseract OCR chunks from the actual supplied original chart only.',unchanged_deployment_evaluation_retrieval=True,underlying_tables_withheld_from_model=True,no_new_model_outputs_yet=True,pre_QA_replacement_of_five_chart_metadata_draft=True))

if __name__=='__main__':main()
