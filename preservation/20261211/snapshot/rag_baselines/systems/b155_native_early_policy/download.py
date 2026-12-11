"""Low-rate native PDF download with explicit version hints and development-first order."""
import hashlib,json,time
from pathlib import Path
import requests
from systems.b155_native_early_policy.reserve import ROOT,HERE,digest

def atomic(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def main():
 rows=list(map(json.loads,(HERE/'source_questions.jsonl').read_text().splitlines()));docs={}
 for r in rows:
  d=r['document_id'];v=docs.setdefault(d,{'document_id':d,'split':r['cascade_split'],'versions':set()});assert v['split']==r['cascade_split'];v['versions'].add(r['pdf_identifier'])
 for v in docs.values():
  versions={s for s in v['versions'] if s!=v['document_id']};assert len(versions)<=1,('Conflicting explicit annotation versions',v);v['pdf_identifier']=next(iter(versions)) if versions else v['document_id'];v['versions']=sorted(v['versions'])
 ordered=sorted(docs.values(),key=lambda r:({'fit':0,'calibration':1,'confirmation':2}[r['split']],digest(r['document_id'])));atomic(HERE/'DOCUMENT_DOWNLOAD_PLAN.json',{'documents':ordered,'source_only':True,'qa_or_model_outcomes_used_for_order':False});(HERE/'pdf').mkdir(exist_ok=True);log=HERE/'PDF_DOWNLOADS.jsonl';done={}
 if log.exists():done={r['document_id']:r for r in map(json.loads,log.read_text().splitlines())}
 session=requests.Session();session.headers['User-Agent']='Document-RAG research; low-rate public source PDF preparation';failures=[]
 for row in ordered:
  d=row['document_id'];path=HERE/'pdf'/f'{d}.pdf'
  if d in done and path.exists() and path.read_bytes().startswith(b'%PDF'):continue
  tick=time.perf_counter();url='https://arxiv.org/pdf/'+row['pdf_identifier'];success=False
  for attempt in range(3):
   try:
    resp=session.get(url,timeout=(20,100),stream=True);resp.raise_for_status();parts=[];n=0
    for b in resp.iter_content(1024*1024):
     n+=len(b)
     if n>100*1024*1024:raise ValueError('Source PDF exceeds100MiB safety bound')
     parts.append(b)
    body=b''.join(parts);assert body.startswith(b'%PDF'),('Not PDF',resp.headers.get('Content-Type'));tmp=path.with_suffix('.tmp');tmp.write_bytes(body);tmp.replace(path);v={'document_id':d,'pdf_identifier':row['pdf_identifier'],'split':row['split'],'url':url,'sha256':hashlib.sha256(body).hexdigest(),'bytes':len(body)};done[d]=v
    with log.open('a') as f:f.write(json.dumps(v)+'\n')
    success=True;print(json.dumps({'downloaded':d,'split':row['split'],'done':len(done),'total':len(ordered)}),flush=True);break
   except Exception as e:
    print(json.dumps({'document':d,'attempt':attempt+1,'error':repr(e)}),flush=True)
    if attempt<2:time.sleep(5*(attempt+1))
  if not success:failures.append({'document_id':d,'url':url})
  for name,splits in [('DEVELOPMENT_DOWNLOAD_READY.json',{'fit','calibration'}),('CONFIRMATION_DOWNLOAD_READY.json',{'confirmation'})]:
   needed={r['document_id'] for r in ordered if r['split'] in splits}
   if needed<=set(done) and not (HERE/name).exists():atomic(HERE/name,{'documents':len(needed),'document_ids':sorted(needed),'no_student_answers_on_confirmation':True})
  atomic(HERE/'DOWNLOAD_STATUS.json',{'downloaded':len(done),'expected':len(ordered),'pdf_bytes':sum(v['bytes'] for v in done.values()),'failures':failures,'completed_pass':False});time.sleep(max(0.,3.-(time.perf_counter()-tick)))
 atomic(HERE/'DOWNLOAD_STATUS.json',{'downloaded':len(done),'expected':len(ordered),'pdf_bytes':sum(v['bytes'] for v in done.values()),'failures':failures,'completed_pass':True,'no_replacements_selected_using_model_outcomes':True})
if __name__=='__main__':main()
