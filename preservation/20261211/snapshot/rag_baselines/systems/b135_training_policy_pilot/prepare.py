import json,hashlib,concurrent.futures,subprocess,os,re
from pathlib import Path
from collections import Counter
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b135_training_policy_pilot'
rows=[json.loads(l) for l in (ROOT/'experiments/b99_balanced1500_eval/data/train.jsonl').open()]
# One question per source document; balanced 8 questions per dataset/planning cell per half.
rank=lambda x:hashlib.sha256(('b135-fixed-panel-v1'+x).encode()).hexdigest()
bydoc={}
for r in sorted(rows,key=lambda r:rank(r['id'])):bydoc.setdefault((r['dataset'],r['document_id']),r)
selected=[];used=set();counts=Counter()
for split in ['selection','confirmation']:
 for dataset in sorted({r['dataset'] for r in rows}):
  for planning in ['single_hop','bridge','parallel','compositional']:
   available=[r for k,r in bydoc.items() if k not in used and r['dataset']==dataset and r['planning_structure']==planning]
   assert len(available)>=8,(dataset,planning,len(available))
   for r in sorted(available,key=lambda r:rank(r['id']))[:8]:
    used.add((r['dataset'],r['document_id']));selected.append({**r,'pilot_split':split})
assert len(selected)==128
assert not {r['document_id'] for r in selected if r['pilot_split']=='selection'}&{r['document_id'] for r in selected if r['pilot_split']=='confirmation'}
# Ensure no exact benchmark-question leakage; original source audit additionally certifies held-out source separation.
for rel in ['experiments/b99_balanced1500_eval/data/eval.jsonl','experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl']:
 ev=[json.loads(l) for l in (ROOT/rel).open()];assert not {r['question'].strip().lower() for r in selected}&{r['question'].strip().lower() for r in ev}
minimal=[{k:r[k] for k in ['id','dataset','question','candidate_pages','document_id','planning_structure','answer_cardinality','pilot_split']} for r in selected]
(EXP/'data/questions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in minimal))
(EXP/'data/diagnostic.jsonl').write_text(''.join(json.dumps({'question_id':r['id'],'dataset':r['dataset'],'question':r['question'],'reference_answer':r['reference_answer']})+'\n' for r in selected))
# Reuse image OCR when the original asset name matches exactly; OCR remaining images, never gold evidence.
cache={}
for parent in [ROOT/'b75_b5_text_records_v1/ocr',*list((ROOT/'b75_b5_text_records_v1/shards').glob('*/ocr'))]:
 for p in parent.glob('*.json'):
  v=json.loads(p.read_text())
  for im,txt in zip(v.get('image_paths',[]),v.get('pages',[])):cache[Path(im).name]=txt
images={p['sha256']:p for r in selected for p in r['candidate_pages']}
TESS='/lustre/orion/lrn088/scratch/faisalf/envs/b75_tesseract/bin/tesseract'
def one(item):
 sha,p=item;out=EXP/'data/ocr'/f'{sha}.json'
 if out.exists():return json.loads(out.read_text())
 name=re.sub(r'^[0-9a-f]{64}_','',Path(p['path']).name);txt=cache.get(name);method='cached_tesseract'
 if txt is None:
  v=subprocess.run([TESS,p['path'],'stdout'],capture_output=True,text=True,check=True,env={**os.environ,'OMP_THREAD_LIMIT':'1','TESSDATA_PREFIX':'/lustre/orion/lrn088/scratch/faisalf/envs/b75_tesseract/share/tessdata'})
  txt=v.stdout.strip();method='tesseract'
 value={'sha256':sha,'path':p['path'],'text':txt,'method':method}
 out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(value)+'\n');return value
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:ocr=list(pool.map(one,images.items()))
chunks=[]
for r in ocr:
 for start in range(0,len(r['text']),2700):
  chunks.append({'document':r['sha256'],'chunk_id':r['sha256']+'::'+str(start),'text':r['text'][start:start+3000],'rank_in_document':start//2700})
(EXP/'data/chunks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in chunks))
manifest={'questions':128,'selection':64,'confirmation':64,'source_documents':len(used),'cells':dict(Counter(r['dataset']+'::'+r['planning_structure'] for r in selected)), 'source':'balanced train1500; no evaluation outcomes used for panel selection','models':['q3','q35','gemma3_4b','gemma4_e4b','smolvlm2_22b'],'arms':['preserve','evidence_first','conservative'],'selection_metric':'mean(strict,factual,complete); retain preserve unless challenger gain passes paired document bootstrap lower95>0','confirmation':'independent documents; never used to revise selected policy','retrieval':'pilot-local OCR corpus of all candidate pages, including distractors, BM25 SEARCH top5; not gold evidence; differs from full benchmark corpus','corpus_images':len(images),'corpus_chunks':len(chunks),'cached_ocr':sum(r['method']=='cached_tesseract' for r in ocr),'source_isolation_audit':str(ROOT/'experiments/b90_balanced_taxonomy_qa/data/SOURCE_AUDIT.json'),'caps':{'direct':256,'search':160,'locate':192,'visual_ground':320,'text_ground':512,'solver':512}}
(EXP/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest),flush=True)
