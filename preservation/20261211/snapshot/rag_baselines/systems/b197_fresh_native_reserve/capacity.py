"""Metadata-only audit of genuinely unused public human-reference papers."""
import csv,json
from collections import defaultdict
from systems.b156_native_source_clean_policy.reserve import ROOT,HERE as OLD,OLD as PUBLIC,norm,qnorm,answer,version
from systems.b156_native_source_clean_policy.native import read,atomic

HERE=ROOT/'experiments/b197_fresh_native_reserve'

def main():
    ex=json.loads((OLD/'INITIAL_EXCLUSIONS.json').read_text());blocked=set(ex['blocked_document_ids'])
    questions=set(qnorm(q) for q in ex.get('additional_training_question_strings',[]))
    for filename in ex['source_files']:
        from pathlib import Path
        p=Path(filename)
        if not p.exists():continue
        with p.open() as stream:
            rows=csv.DictReader(stream) if p.suffix=='.csv' else (json.loads(line) for line in stream if line.strip())
            questions.update(qnorm(row.get('question','')) for row in rows)
    questions.discard('')
    for split in ['fit','calibration','confirmation']:
        for r in read(OLD/'splits'/split/'source_questions.jsonl'):
            blocked.add(r['document_id']);questions.add(qnorm(r['question']))
    pools={'figure_or_table':defaultdict(list),'prose':defaultdict(list)};seen=set()
    def add(row):
        key=(row['document_id'],qnorm(row['question']))
        if key in seen or key[0] in blocked or key[1] in questions or not row['reference_answer'].strip():return
        seen.add(key);pools[row['stratum']][key[0]].append(row)
    for name in ['SPIQA_testC.json','SPIQA_testB.json']:
        for doc,r in json.loads((PUBLIC/'native_spiqa'/name).read_text()).items():
            d=norm(doc) or norm(r.get('arxiv_url',''))
            if not d or d in blocked:continue
            for i,q in enumerate(r['question']):
                if not (r['Is_figure_in_evidence'][i] or r['Is_table_in_evidence'][i]):continue
                ref=answer(r['answer'][i]) if name=='SPIQA_testC.json' else r['composition'][i].strip()
                add(dict(document_id=d,pdf_identifier=version(d,r),question=q,reference_answer=ref,
                    dataset='spiqa_native_testC' if name=='SPIQA_testC.json' else 'spiqa_native_testB_qasa',
                    source_question_key=r['question_key'][i],stratum='figure_or_table',reference_origin='human'))
    qfiles=[PUBLIC/'native_qasper/qasper-train-v0.3.json',PUBLIC/'native_qasper/qasper-dev-v0.3.json',OLD/'public_metadata/qasper-test-v0.3.json']
    for path in qfiles:
        for doc,r in json.loads(path.read_text()).items():
            d=norm(doc)
            if not d or d in blocked:continue
            for qa in r['qas']:
                valid=[a['answer'] for a in qa['answers'] if answer(a['answer'])]
                if not valid:continue
                floats=[a for a in valid if any('FLOAT SELECTED:' in e for e in a.get('evidence',[]))]
                plain=[a for a in valid if not any('FLOAT SELECTED:' in e for e in a.get('evidence',[]))]
                selected=floats[0] if floats else plain[0]
                add(dict(document_id=d,pdf_identifier=version(d,r),question=qa['question'],reference_answer=answer(selected),
                    dataset='qasper_native',source_question_key=qa['question_id'],stratum='figure_or_table' if floats else 'prose',reference_origin='human'))
    summary={s:dict(papers=len(p),questions=sum(map(len,p.values()))) for s,p in pools.items()}
    atomic(HERE/'CAPACITY.json',dict(blocked_papers=len(blocked),available=summary,
        metadata_only=True,answers_generated_or_inspected=False,old_native_all_three_splits_excluded=True,
        note='Capacity audit only. No new confirmation selected; no corpus downloaded or scored.'))
    print(json.dumps(summary))
    return pools,blocked,questions

if __name__=='__main__':main()
