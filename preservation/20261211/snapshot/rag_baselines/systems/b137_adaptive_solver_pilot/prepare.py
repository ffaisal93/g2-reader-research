"""Reserve fresh document groups; construct label-free inputs and shared OCR corpus."""
from pathlib import Path
import json,hashlib,re,os,subprocess,concurrent.futures
from collections import Counter
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b137_adaptive_solver_pilot';OLD=ROOT/'experiments/b135_training_policy_pilot'
def read(p):return [json.loads(l) for l in p.open() if l.strip()]
old=read(OLD/'data/questions.jsonl');alltrain=read(ROOT/'experiments/b99_balanced1500_eval/data/train.jsonl');lookup={r['id']:r for r in alltrain};used={r['document_id'] for r in old}
old_relevant={p['sha256'] for r in old for p in r['candidate_pages'] if p['id'] in lookup[r['id']]['relevant_page_ids']}
rank=lambda r:hashlib.sha256(('b137-fresh-confirmation-v1'+r['id']).encode()).hexdigest()
confirm=[]
for dataset in sorted({r['dataset'] for r in alltrain}):
 for planning in ['single_hop','bridge','parallel','compositional']:
  options=sorted([r for r in alltrain if r['dataset']==dataset and r['planning_structure']==planning and r['document_id'] not in used],key=rank);n=0
  for r in options:
   if r['document_id'] in used:continue
   relevant={p['sha256'] for p in r['candidate_pages'] if p['id'] in r['relevant_page_ids']}
   if relevant&old_relevant:continue
   used.add(r['document_id']);confirm.append(r);n+=1
   if n==12:break
  assert n==12,(dataset,planning,n)
rows=[{**r,'pilot_split':'development'} for r in old]+[{**r,'pilot_split':'confirmation'} for r in confirm]
assert len(rows)==224 and len(confirm)==96
newrelevant={p['sha256'] for r in confirm for p in r['candidate_pages'] if p['id'] in r['relevant_page_ids']};assert not newrelevant&old_relevant
keep=['id','dataset','question','candidate_pages','document_id','planning_structure','answer_cardinality','pilot_split']
(EXP/'data/questions.jsonl').write_text(''.join(json.dumps({k:r[k] for k in keep})+'\n' for r in rows))
(EXP/'data/diagnostic.jsonl').write_text(''.join(json.dumps({'question_id':r['id'],'dataset':r['dataset'],'question':r['question'],'reference_answer':lookup[r['id']]['reference_answer']})+'\n' for r in rows))
# OCR all candidate pages, including distractors; never use reference/evidence annotations as corpus text.
images={p['sha256']:p for r in rows for p in r['candidate_pages']};ocrdir=EXP/'data/ocr';ocrdir.mkdir(exist_ok=True)
TESS='/lustre/orion/lrn088/scratch/faisalf/envs/b75_tesseract/bin/tesseract'
def one(item):
 sha,p=item;dest=ocrdir/f'{sha}.json';prior=OLD/'data/ocr'/dest.name
 if dest.exists():return json.loads(dest.read_text())
 if prior.exists():v=json.loads(prior.read_text())
 else:
  r=subprocess.run([TESS,p['path'],'stdout'],capture_output=True,text=True,check=True,env={**os.environ,'OMP_THREAD_LIMIT':'1','TESSDATA_PREFIX':'/lustre/orion/lrn088/scratch/faisalf/envs/b75_tesseract/share/tessdata'})
  v={'sha256':sha,'path':p['path'],'text':r.stdout.strip(),'method':'tesseract'}
 dest.write_text(json.dumps(v)+'\n');return v
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:ocr=list(pool.map(one,images.items()))
chunks=[]
for r in ocr:
 for start in range(0,len(r['text']),2700):chunks.append({'document':r['sha256'],'chunk_id':r['sha256']+'::'+str(start),'text':r['text'][start:start+3000],'rank_in_document':start//2700})
corpus=EXP/'data/corpus/all';corpus.mkdir(parents=True,exist_ok=True);(corpus/'chunks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in chunks))
# Only reuse label-independent visual roles; all text notes and solvers are rerun on the expanded shared corpus.
for family in ['q3','q35','gemma4_e4b']:
 stage=EXP/'evaluation'/family/'stages';stage.mkdir(parents=True,exist_ok=True)
 for r in old:
  stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';v=json.loads((OLD/'evaluation'/family/'stages'/stem).read_text());names=['direct','search','locate','visual_evidence'];out={'id':r['id'],'generation':{k:v['generation'][k] for k in names},**{k:v[k] for k in names}}
  (stage/stem).write_text(json.dumps(out)+'\n')
manifest={'status':'prepared','models':['q3','q35','gemma4_e4b'],'development_questions':128,'fresh_confirmation_questions':96,'development_prior_use':'all128previouslyobserved; development only, never called fresh','confirmation_document_overlap':0,'confirmation_relevant_hash_overlap':0,'data_source':'balanced train1500 only; no benchmark outcomes used','fresh_confirmation_cells':dict(Counter(r['dataset']+'::'+r['planning_structure'] for r in confirm)),'corpus_images':len(images),'corpus_chunks':len(chunks),'retrieval':'same expanded label-free OCR corpus for all train/confirmation; original request BM25 top5; no gold text/evidence','reuse':'cached visual stages only; text notes and all solver outputs regenerated','caps':{'direct':256,'search':160,'locate':192,'visual_ground':320,'text_ground':512,'solver':512},'primary_metric':'mean(strict,factual,complete); report strict separately','confirmation_rule':'freeze learners and operating points before reading confirmation judgments; one final audit','cost_accounting':'direct1call, fulladaptive6calls; earlygate expected1+5*escalation_rate plus lightweight feature/gate compute','questions_sha256':hashlib.sha256((EXP/'data/questions.jsonl').read_bytes()).hexdigest()}
(EXP/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest),flush=True)
