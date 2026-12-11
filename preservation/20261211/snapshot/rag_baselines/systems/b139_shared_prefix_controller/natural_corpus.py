"""Add the whole audited image pool to a shared transfer retrieval index.

Only page pixels are indexed: no reference answers, relevant-position labels or
teacher evidence notes. Both fixed and adaptive methods use the same index.
"""
import concurrent.futures,hashlib,json,os,subprocess
from pathlib import Path
from systems.b139_shared_prefix_controller.reserve_natural import ROOT,EXP
def main():
 dest=EXP/'natural_transfer';cache=dest/'ocr';cache.mkdir(exist_ok=True)
 paths=set()
 for split in ['train','validation']:
  for line in (ROOT/f'b75_qwen3vl32b_evidence_teacher_v1/sft_final_audited/{split}.jsonl').open():
   r=json.loads(line);paths.update(c['image'] for m in r['messages'] if m['role']=='user' for c in m['content'] if c['type']=='image')
 def read(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest(),p
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:images=dict(pool.map(read,sorted(paths)))
 old=list(map(json.loads,(EXP/'data/corpus/all/chunks.jsonl').read_text().splitlines()));indexed={r['document'] for r in old};pending=[(sha,p) for sha,p in images.items() if sha not in indexed]
 def ocr(item):
  sha,path=item;target=cache/(sha+'.json')
  if target.exists():return json.loads(target.read_text())
  cmd=['/lustre/orion/lrn088/scratch/faisalf/envs/b75_tesseract/bin/tesseract',path,'stdout']
  out=subprocess.run(cmd,capture_output=True,text=True,check=True,env={**os.environ,'OMP_THREAD_LIMIT':'1','TESSDATA_PREFIX':'/lustre/orion/lrn088/scratch/faisalf/envs/b75_tesseract/share/tessdata'})
  r={'sha256':sha,'path':path,'text':out.stdout.strip(),'method':'tesseract'};target.write_text(json.dumps(r)+'\n');return r
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
  for n,r in enumerate(pool.map(ocr,pending)):
   for start in range(0,len(r['text']),2700):old.append({'document':r['sha256'],'chunk_id':r['sha256']+'::'+str(start),'rank_in_document':start//2700,'text':r['text'][start:start+3000]})
   if n%100==0:print(json.dumps({'ocr_pages_done':n+1,'total_new_pages':len(pending)}),flush=True)
 target=dest/'corpus/all';target.mkdir(parents=True,exist_ok=True);(target/'chunks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in old))
 manifest={'indexed_unique_pages':len(indexed|set(images)),'new_pages':len(pending),'chunks':len(old),'reference_answers_indexed':False,'relevant_position_labels_used':False,'pool':'all audited accepted original image inputs plus the balanced training image corpus','question_subset_used_to_choose_index_pages':False,'retrieval_identical_for_all_methods':True}
 (dest/'CORPUS.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest),flush=True)
if __name__=='__main__':main()
