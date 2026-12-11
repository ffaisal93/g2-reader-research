"""Small official human TRAIN chart curriculum; no test/val data downloads."""
import concurrent.futures, hashlib, json, re, time, urllib.parse, urllib.request
from pathlib import Path
from systems.b156_native_source_clean_policy.native import ROOT, read, write, atomic
HERE=ROOT/'experiments/b270_human_chart_training'
def norm(s):return ' '.join(re.findall(r'\w+',s.lower()))
def bucket(q):
    q=q.lower()
    if re.search(r'\b(sum|difference|ratio|average|total|subtract|times|how many more|how much more)\b',q):return 'arithmetic'
    if 'how many' in q:return 'counting'
    if re.search(r'\b(highest|lowest|largest|smallest|maximum|minimum|greater|less than|more than|fewer)\b',q):return 'comparison'
    return 'lookup_or_other'

def main():
    meta=json.loads((HERE/'DOWNLOAD_METADATA.json').read_text());raw=json.loads((HERE/'data/train_human.json').read_text());blocked=set();files=[]
    for name in ['experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl','experiments/b99_balanced1500_eval/data/eval.jsonl','experiments/b156_native_source_clean_policy/splits/calibration/source_questions.jsonl','experiments/b156_native_source_clean_policy/splits/confirmation/source_questions.jsonl','experiments/b197_fresh_native_reserve/splits/confirmation/source_questions.jsonl','experiments/b146_cached_confidence_probe/native_confirmation/source_questions.jsonl']:
        p=ROOT/name
        if p.exists():blocked.update(norm(r['question']) for r in read(p));files.append(str(p))
    selected=[];used=set()
    for kind in ['arithmetic','counting','comparison','lookup_or_other']:
        pool=sorted([r for r in raw if bucket(r['query'])==kind and norm(r['query']) not in blocked],key=lambda r:hashlib.sha256(('human-chart270'+r['imgname']+r['query']).encode()).hexdigest());count=0
        for r in pool:
            if r['imgname'] in used:continue
            assert Path(r['imgname']).name==r['imgname'] and r['imgname'].lower().endswith('.png')
            used.add(r['imgname']);selected.append(dict(id='chart_train_'+hashlib.sha256((r['imgname']+r['query']).encode()).hexdigest()[:24],chart_id=r['imgname'],question=r['query'],reference_answer=str(r['label']),sampling_bucket=kind,split='fit',reference_origin='official_human_train'));count+=1
            if count==32:break
        assert count==32,(kind,count)
    write(HERE/'data/reserved_human_train.jsonl',selected)
    def get(rel,dest,signature=None):
        if dest.exists():data=dest.read_bytes()
        else:
            url='https://raw.githubusercontent.com/vis-nlp/ChartQA/'+meta['commit']+'/'+urllib.parse.quote('ChartQA Dataset/train/'+rel)
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'document-qa-training-audit'}),timeout=45) as response:data=response.read()
                    break
                except Exception:
                    if attempt==2:raise
                    time.sleep(1)
            dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix('.part');temp.write_bytes(data);temp.replace(dest)
        assert not data.startswith(b'version https://git-lfs.github.com'),('Unresolved LFS pointer',rel)
        if signature:assert data.startswith(signature),(rel,data[:40])
        return dict(path=str(dest),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
    def one(r):
        image=get('png/'+r['chart_id'],HERE/'images'/r['chart_id'],b'\x89PNG\r\n\x1a\n');table=get('tables/'+Path(r['chart_id']).with_suffix('.csv').name,HERE/'tables'/Path(r['chart_id']).with_suffix('.csv').name)
        return dict(r,image=image,underlying_table=table)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(one,selected))
    unique=[];hashes=set();duplicates=0
    for r in rows:
        if r['image']['sha256'] in hashes:duplicates+=1;continue
        hashes.add(r['image']['sha256']);unique.append(r)
    for kind in ['arithmetic','counting','comparison','lookup_or_other']:
        need=32-sum(r['sampling_bucket']==kind for r in unique)
        pool=sorted([r for r in raw if bucket(r['query'])==kind and norm(r['query']) not in blocked],key=lambda r:hashlib.sha256(('human-chart270'+r['imgname']+r['query']).encode()).hexdigest())
        for r in pool:
            if not need:break
            if r['imgname'] in used:continue
            used.add(r['imgname']);candidate=one(dict(id='chart_train_'+hashlib.sha256((r['imgname']+r['query']).encode()).hexdigest()[:24],chart_id=r['imgname'],question=r['query'],reference_answer=str(r['label']),sampling_bucket=kind,split='fit',reference_origin='official_human_train'))
            if candidate['image']['sha256'] in hashes:duplicates+=1;continue
            hashes.add(candidate['image']['sha256']);unique.append(candidate);need-=1
        assert not need,(kind,need)
    rows=unique
    assert len(rows)==128 and len(hashes)==128
    write(HERE/'data/reserved_human_train.jsonl',[{k:v for k,v in r.items() if k not in ['image','underlying_table']} for r in rows])
    write(HERE/'data/human_train_sources.jsonl',rows)
    atomic(HERE/'SOURCE_AUDIT.json',dict(questions=128,charts=128,duplicate_image_bytes_excluded=duplicates,split='Official human TRAIN only',sampling='Fixed hash, one question per unique image bytes,32 per broad question-form sampling bucket; duplicate-byte replacements precede every QA output. Buckets are not expert taxonomy labels.',exact_question_overlap_with_known_evaluation=False,blocked_question_files=files,underlying_tables_are_label_audit_material_not_extra_online_evidence=True,no_student_training_or_QA_outputs_yet=True,metadata_sha256=meta['sha256'],commit=meta['commit'],cross_dataset_semantic_image_identity_not_proven=True,pretraining_overlap_unknown=True,total_download_bytes=sum(r['image']['bytes']+r['underlying_table']['bytes'] for r in rows)))

if __name__=='__main__':main()
