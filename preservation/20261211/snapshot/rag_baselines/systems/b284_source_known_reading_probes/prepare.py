"""Construct locally checkable reading probes using source pixels/OCR only.

No question answers, ChartQA CSVs, or evaluation records are read here.
OCR confidence is an eligibility heuristic, not a correctness certificate.
"""
import concurrent.futures,csv,hashlib,io,json,os,re,subprocess
from pathlib import Path
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
HERE=ROOT/'experiments/b284_source_known_reading_probes'
SOURCE=ROOT/'experiments/b283_human_chart_expert_rollouts'
BIN=ROOT.parent/'envs/b75_tesseract/bin/tesseract'
NUMBER=re.compile(r'^[−-]?\d[\d,]*(?:\.\d+)?%?$')

def one(row):
    page=row['candidate_pages'][0];dest=HERE/'ocr_tsv'/(page['sha256']+'.tsv');dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        env=dict(os.environ,OMP_THREAD_LIMIT='1',TESSDATA_PREFIX=str(ROOT.parent/'envs/b75_tesseract/share/tessdata'))
        value=subprocess.run([str(BIN),page['path'],'stdout','tsv'],check=True,capture_output=True,text=True,env=env)
        dest.write_text(value.stdout)
    lines={}
    for word in csv.DictReader(io.StringIO(dest.read_text()),delimiter='\t'):
        if word['level']=='5' and word['text'].strip():lines.setdefault(tuple(word[k] for k in ['page_num','block_num','par_num','line_num']),[]).append(word)
    all_words=[w for words in lines.values() for w in words]
    numbers=sorted(set(w['text'] for w in all_words if NUMBER.fullmatch(w['text']) and float(w['conf'])>=95))
    passage=' '.join(' '.join(c['text'] for c in row['policy_chunks']).split())
    candidates=[]
    for words in lines.values():
        for i,w in enumerate(words):
            if not NUMBER.fullmatch(w['text']) or float(w['conf'])<95:continue
            previous=words[max(0,i-3):i]
            if not previous or any(float(p['conf'])<95 for p in previous):continue
            anchor=' '.join(p['text'] for p in previous)
            if not any(c.isalpha() for c in anchor) or len(anchor)<4:continue
            literal=anchor+' '+w['text']
            if passage.count(literal)!=1:continue
            alternatives=[n for n in numbers if n!=w['text'] and n.endswith('%')==w['text'].endswith('%')]
            if not alternatives:continue
            number=lambda s:float(s.replace(',','').replace('%','').replace('−','-'))
            other=min(alternatives,key=lambda s:(abs(number(s)-number(w['text'])),s))
            overlap=len(set(re.findall(r'[a-z]+',anchor.lower()))&set(re.findall(r'[a-z]+',row['question'].lower())))
            candidates.append(dict(anchor=anchor,answer=w['text'],distractor=other,line=' '.join(p['text'] for p in words),bbox=[int(w[k]) for k in ['left','top','width','height']],confidence=float(w['conf']),overlap=overlap))
    if not candidates:return None
    probe=sorted(candidates,key=lambda p:(-p['overlap'],hashlib.sha256((row['id']+p['line']).encode()).hexdigest()))[0]
    return dict(id=row['id'],source_group_id=row['source_group_id'],question=row['question'],candidate_pages=row['candidate_pages'],policy_chunks=row['policy_chunks'],probe=probe,label_origin='high-confidence literal OCR binding; requires manual source validation',no_qa_gold_or_csv_seen=True)

def main():
    rows=read(SOURCE/'INPUTS.jsonl')
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:values=list(pool.map(one,rows))
    eligible=[v for v in values if v];write(HERE/'ELIGIBLE.jsonl',eligible)
    atomic(HERE/'PREPARATION.json',dict(total=len(rows),eligible=len(eligible),source='official human ChartQA TRAIN',no_eval_records=True,no_qa_answers_or_csv_seen=True,confidence_threshold=95,probe_is_reading_not_original_question=True,not_a_verified_correctness_signal=True))
    print(json.dumps(dict(total=len(rows),eligible=len(eligible))))

if __name__=='__main__':main()
