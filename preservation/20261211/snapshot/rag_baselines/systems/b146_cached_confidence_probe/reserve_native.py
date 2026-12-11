"""Freeze a new human-written, native-source confirmation cohort using metadata only."""
import csv,hashlib,json,re
from pathlib import Path
from systems.b139_shared_prefix_controller.run import ROOT,atomic
HERE=ROOT/'experiments/b146_cached_confidence_probe'
def norm(s):
    m=re.search(r'\d{4}\.\d{4,5}',str(s));return m.group() if m else ''
def qa_norm(s):return ' '.join(re.findall(r'\w+',s.lower()))
def answer(a):
    if a.get('unanswerable'):return ''
    if a.get('free_form_answer'):v=a['free_form_answer']
    elif a.get('yes_no') is not None:v='Yes' if a['yes_no'] else 'No'
    else:v='; '.join(a.get('extractive_spans',[]))
    return '' if re.search(r'(?:BIBREF|TABREF|FIGREF)\d+',v) else v.strip()
def main():
    dest=HERE/'native_confirmation'
    if (dest/'RESERVATION.json').exists():raise RuntimeError('Already reserved')
    blocked=set();questions=set();source_files=[]
    # Conservative: exclude every official benchmark target AND distractor document.
    for p in sorted((ROOT/'benchmarks/VisDoM_official').glob('*/*.csv')):
        source_files.append(str(p))
        with p.open() as f:
            for r in csv.DictReader(f):
                for k in ['doc_id','doc_path','documents']:blocked.update(re.findall(r'\d{4}\.\d{4,5}',r.get(k,'')))
                questions.add(qa_norm(r.get('question','')))
    for p in [ROOT/'sft_1000_v2/manifest.jsonl',ROOT/'experiments/b139_shared_prefix_controller/data/questions.jsonl',ROOT/'experiments/b139_shared_prefix_controller/natural_transfer/generation.jsonl',ROOT/'experiments/b140_broad_coverage_controller/data/generation.jsonl',ROOT/'experiments/b144_primary_aligned_controller/data/test/generation.jsonl']:
        source_files.append(str(p))
        for r in map(json.loads,p.read_text().splitlines()):
            blocked.add(norm(r.get('document_id','')));questions.add(qa_norm(r['question']))
    spiqa=json.loads((HERE/'native_spiqa/SPIQA_testC.json').read_text());visual=[]
    for doc,r in spiqa.items():
        if norm(doc) in blocked:continue
        choices=[]
        for i,q in enumerate(r['question']):
            a=r['answer'][i];text=answer(a)
            if not text or qa_norm(q) in questions:continue
            if not (r['Is_figure_in_evidence'][i] or r['Is_table_in_evidence'][i]):continue
            choices.append({'document_id':norm(doc),'question':q,'reference_answer':text,'dataset':'spiqa_native_testC','source_question_key':r['question_key'][i],'stratum':'figure_or_table','public_source':'https://huggingface.co/datasets/google/spiqa'})
        if choices:visual.append(min(choices,key=lambda x:hashlib.sha256(('native-reserve-v1'+x['question']).encode()).hexdigest()))
    visual=sorted(visual,key=lambda x:hashlib.sha256(('native-reserve-v1'+x['document_id']).encode()).hexdigest())[:100];assert len(visual)==100,len(visual);used={r['document_id'] for r in visual};prose=[]
    for name in ['qasper-train-v0.3.json','qasper-dev-v0.3.json']:
        qasper=json.loads((HERE/'native_qasper'/name).read_text())
        for doc,r in qasper.items():
            if norm(doc) in blocked|used:continue
            choices=[]
            for qa in r['qas']:
                if qa_norm(qa['question']) in questions:continue
                valid=[v['answer'] for v in qa['answers'] if answer(v['answer'])]
                if not valid:continue
                # This half is prose-evidence QA, selected using public annotations only.
                a=valid[0]
                if any('FLOAT SELECTED:' in e for e in a.get('evidence',[])):continue
                choices.append({'document_id':norm(doc),'question':qa['question'],'reference_answer':answer(a),'dataset':'qasper_native','source_question_key':qa['question_id'],'stratum':'prose','public_source':'https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz'})
            if choices:prose.append(min(choices,key=lambda x:hashlib.sha256(('native-reserve-v1'+x['question']).encode()).hexdigest()));used.add(norm(doc))
    prose=sorted(prose,key=lambda x:hashlib.sha256(('native-reserve-v1'+x['document_id']).encode()).hexdigest())[:100];assert len(prose)==100,len(prose)
    rows=sorted(visual+prose,key=lambda x:hashlib.sha256(('native-order-v1'+x['document_id']).encode()).hexdigest());generation=[];diagnostic=[]
    for r in rows:
        uid='native_'+hashlib.sha256((r['dataset']+r['source_question_key']+r['question']).encode()).hexdigest()[:24];generation.append({k:v for k,v in dict(r,id=uid,source_group_id=r['document_id']).items() if k!='reference_answer'});diagnostic.append({'question_id':uid,'question':r['question'],'reference_answer':r['reference_answer'],'dataset':r['dataset']})
    dest.mkdir(parents=True,exist_ok=True)
    for name,values in [('source_questions.jsonl',generation),('diagnostic.jsonl',diagnostic)]: (dest/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in values))
    assert len({r['document_id'] for r in rows})==200 and not ({r['document_id'] for r in rows}&blocked)
    atomic(dest/'RESERVATION.json',{'questions':200,'unique_source_papers':200,'strata':{'figure_or_table':100,'prose':100},'source_document_overlap_with_any_official_target_distractor_or_prior_sft_pilot':0,'exact_normalized_question_overlap':0,'outcomes_generated_or_inspected':False,'selection':'hash-sorted paper/question IDs, one eligible human-written QA per new source paper; metadata only','source_questions_sha256':hashlib.sha256((dest/'source_questions.jsonl').read_bytes()).hexdigest(),'excluded_metadata_sources':source_files,'scope':'new native scientific-document confirmation cohort; not the full VisDoM benchmark; source retrieval and serving not yet run','protocol':'freeze controller from training/calibration before any model answers on this cohort; primary all-three-metric <=1pp loss and >=5% measured GPU saving for each model, paired sensitivity separately; charge every prefix/probe/fallback call'})
    print(json.dumps({'reserved':len(rows),'new_documents':200,'strata':{'figure_or_table':100,'prose':100}}))
if __name__=='__main__':main()
