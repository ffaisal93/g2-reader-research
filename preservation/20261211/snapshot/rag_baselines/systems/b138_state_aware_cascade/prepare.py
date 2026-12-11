"""Split old outcomes into fit/calibration and reserve new confirmation documents."""
import json,hashlib,subprocess,concurrent.futures,os
from pathlib import Path
from collections import Counter
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b138_state_aware_cascade';OLD=ROOT/'experiments/b137_adaptive_solver_pilot'
read=lambda p:[json.loads(l) for l in p.open() if l.strip()]
allrows=read(ROOT/'experiments/b99_balanced1500_eval/data/train.jsonl');lookup={r['id']:r for r in allrows};old=read(OLD/'data/questions.jsonl');used={r['document_id'] for r in old}
rank=lambda r:hashlib.sha256(('b138-source-split-v1'+r['id']).encode()).hexdigest()
prior={p['sha256'] for r in old for p in r['candidate_pages'] if p['id'] in lookup[r['id']]['relevant_page_ids']};rows=[]
for d in sorted({r['dataset'] for r in old}):
 for planning in ['single_hop','bridge','parallel','compositional']:
  cell=sorted([r for r in old if r['dataset']==d and r['planning_structure']==planning],key=rank);assert len(cell)==28
  rows += [{**r,'cascade_split':'fit' if i<20 else 'calibration'} for i,r in enumerate(cell)]
  candidates=sorted([r for r in allrows if r['dataset']==d and r['planning_structure']==planning and r['document_id'] not in used],key=rank);n=0
  for r in candidates:
   if r['document_id'] in used:continue
   hashes={p['sha256'] for p in r['candidate_pages'] if p['id'] in r['relevant_page_ids']}
   if hashes&prior:continue
   used.add(r['document_id']);rows.append({**r,'cascade_split':'confirmation'});n+=1
   if n==12:break
  assert n==12
keep=['id','question','dataset','candidate_pages','document_id','planning_structure','answer_cardinality','cascade_split'];rows=sorted(rows,key=lambda r:({'fit':0,'calibration':1,'confirmation':2}[r['cascade_split']],rank(r)))
assert Counter(r['cascade_split'] for r in rows)=={'fit':160,'calibration':64,'confirmation':96}
(EXP/'data/questions.jsonl').write_text(''.join(json.dumps({k:r[k] for k in keep})+'\n' for r in rows))
(EXP/'data/diagnostic.jsonl').write_text(''.join(json.dumps({'question_id':r['id'],'dataset':r['dataset'],'question':r['question'],'reference_answer':lookup[r['id']]['reference_answer']})+'\n' for r in rows))
# Index all training-pool input pages once; future holdouts do not change the corpus.
images={p['sha256']:p for r in allrows for p in r['candidate_pages']};cache=EXP/'data/ocr';cache.mkdir(exist_ok=True)
TESS='/lustre/orion/lrn088/scratch/faisalf/envs/b75_tesseract/bin/tesseract'
def ocr(item):
 sha,p=item;dest=cache/f'{sha}.json';prior=OLD/'data/ocr'/dest.name
 if dest.exists():return json.loads(dest.read_text())
 if prior.exists():value=json.loads(prior.read_text())
 else:
  result=subprocess.run([TESS,p['path'],'stdout'],capture_output=True,text=True,check=True,env={**os.environ,'OMP_THREAD_LIMIT':'1','TESSDATA_PREFIX':'/lustre/orion/lrn088/scratch/faisalf/envs/b75_tesseract/share/tessdata'})
  value={'sha256':sha,'text':result.stdout.strip(),'path':p['path'],'method':'tesseract'}
 dest.write_text(json.dumps(value)+'\n');return value
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:pages=list(pool.map(ocr,images.items()))
chunks=[]
for p in pages:
 for start in range(0,len(p['text']),2700):chunks.append({'document':p['sha256'],'chunk_id':p['sha256']+'::'+str(start),'rank_in_document':start//2700,'text':p['text'][start:start+3000]})
corpus=EXP/'data/corpus/all';corpus.mkdir(parents=True,exist_ok=True);(corpus/'chunks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in chunks))
# Freeze original-question retrieval for cheap text repair and fusion, with no gold annotations.
import systems.b125_b108_all_b47.run as bm
bm.CHUNKS=EXP/'data/corpus';index=bm.BM25('all')
for r in rows:r['original_chunks']=index.retrieve(r['question'])
(EXP/'data/generation.jsonl').write_text(''.join(json.dumps({k:r[k] for k in [*keep,'original_chunks']})+'\n' for r in rows))
manifest={'fit':160,'calibration':64,'confirmation':96,'prior_outcomes':'all224previousquestions are development now; old confirmation is not called fresh','new_confirmation':'new source documents; no prior relevant-image hash overlap','corpus':'all2184candidatepages of balanced train1500; no gold evidence text or reference answers in index','images':len(images),'chunks':len(chunks),'question_sha256':hashlib.sha256((EXP/'data/questions.jsonl').read_bytes()).hexdigest(),'models':['q3','q35','gemma4_e4b'],'controller':'frozen model own decoder state and token uncertainty; learned head; no27B at deployment','actions':['STOP','TEXT_REPAIR','FULL'],'note':'generation smoke must pass before model-feature claims; actual overhead and matched baseline measured before cost claims'}
(EXP/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest),flush=True)
