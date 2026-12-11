"""Low-rate public source PDF download; never requests QA or model output."""
import hashlib,json,time
from pathlib import Path
import requests
from systems.b139_shared_prefix_controller.run import ROOT,atomic
HERE=ROOT/'experiments/b146_cached_confidence_probe/native_confirmation'
def main():
    rows=list(map(json.loads,(HERE/'source_questions.jsonl').read_text().splitlines()));(HERE/'pdf').mkdir(exist_ok=True);log=HERE/'PDF_DOWNLOADS.jsonl';done={}
    if log.exists():done={r['document_id']:r for r in map(json.loads,log.read_text().splitlines())}
    session=requests.Session();session.headers['User-Agent']='Document-RAG research source preparation (low-rate public PDF requests)';fail=[]
    for i,r in enumerate(rows):
        doc=r['document_id'];path=HERE/'pdf'/(doc+'.pdf')
        if path.exists() and path.read_bytes().startswith(b'%PDF') and doc in done:continue
        url='https://arxiv.org/pdf/'+doc;tick=time.perf_counter()
        try:
            resp=session.get(url,timeout=(15,90),stream=True);resp.raise_for_status();parts=[];n=0
            for b in resp.iter_content(1024*1024):
                n+=len(b)
                if n>50*1024*1024:raise ValueError('Source PDF exceeds 50 MiB per-document limit')
                parts.append(b)
            body=b''.join(parts);assert body.startswith(b'%PDF'),('Unexpected response',resp.headers.get('Content-Type'));tmp=path.with_suffix('.tmp');tmp.write_bytes(body);tmp.replace(path);v={'document_id':doc,'url':url,'sha256':hashlib.sha256(body).hexdigest(),'bytes':len(body)};done[doc]=v
            with log.open('a') as f:f.write(json.dumps(v)+'\n')
            print(json.dumps({'downloaded':doc,'done':len(done),'reserved':len(rows),'bytes':len(body)}),flush=True)
        except Exception as e:
            fail.append({'document_id':doc,'error':repr(e)});print(json.dumps(fail[-1]),flush=True)
        finally:time.sleep(max(0.,3.-(time.perf_counter()-tick)))
    atomic(HERE/'DOWNLOAD_STATUS.json',{'downloaded':len(done),'reserved':len(rows),'total_pdf_bytes':sum(r['bytes'] for r in done.values()),'failures':fail,'no_replacements_selected_using_model_outcomes':True})
if __name__=='__main__':main()
