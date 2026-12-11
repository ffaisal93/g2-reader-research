"""Prepare fresh source inputs only; never launch or inspect QA answers."""
import fcntl,json,time
from pathlib import Path
from systems.b197_fresh_native_reserve.capacity import HERE,OLD
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b158_native_continuation_value.workflow import run

def main():
    lock=(HERE/'ingestion.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (HERE/'CONFIRMATION_DOWNLOAD_READY.json').exists():time.sleep(25)
    old={r['sha256'] for r in read(OLD/'PDF_DOWNLOADS.jsonl')};new=read(HERE/'PDF_DOWNLOADS.jsonl')
    overlap=old&{r['sha256'] for r in new};assert not overlap,('PDF bytes overlap old source pool',overlap)
    atomic(HERE/'PDF_BYTE_SEPARATION.json',dict(new_papers=len(new),zero_pdf_sha256_overlap_with_all_old_native_sources=True))
    import systems.b156_native_source_clean_policy.native as native
    native.HERE=HERE
    if not (HERE/'ingestion/confirmation/PREPARE.json').exists():native.prepare('confirmation')
    count=json.loads((HERE/'ingestion/confirmation/PREPARE.json').read_text())['shards']//8
    statepath=HERE/'INGESTION_JOBS.json';s=json.loads(statepath.read_text()) if statepath.exists() else dict(index=[],retrieve=[])
    for phase,tasks in [('index',list(range(count))),('retrieve',[0])]:
        while True:
            if phase=='retrieve' and (HERE/'splits/confirmation/INGESTION_READY.json').exists():break
            q=queue();active=any(any(v[0]==j or v[0].startswith(j+'_') for j in s[phase]) for v in q)
            if not active and s[phase]:
                states=[run(['sacct','-n','-X','-j',j,'--format=State','--parsable2']) for j in s[phase]]
                assert not any(any(x in st for x in ['FAILED','OUT_OF_MEMORY']) for st in states),states
                if phase=='index':
                    manifest=read(HERE/'ingestion/confirmation/pdf_manifest.jsonl')
                    if all(sum(1 for _ in (HERE/'embeddings/all'/r['document']).glob('page_*.pt'))==r['pages'] for r in manifest):break
            if not active:
                if len(q)+len(tasks)<=20:
                    j=submit(str(HERE/'frontier'/(phase+'.sbatch')),tasks)
                    if j:s[phase].append(j);atomic(statepath,s)
            time.sleep(25)
    atomic(HERE/'SOURCE_INPUTS_READY.json',dict(source_only=True,qa_answers_generated=False,confirmation_quality_inspected=False))

if __name__=='__main__':main()
