"""Orchestration only: run the original author implementation without method patches."""
import argparse,asyncio,fcntl,hashlib,io,json,os,socket,sys,time,traceback
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'experiments/b338_g2_author_qwen3vl32b';FAMILY='q3vl_32b_author';METHODS=['g2_author_run1']
def read(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def stem(r):return hashlib.sha256(r['id'].encode()).hexdigest()+'.json'
def configure(endpoint,embed_endpoint):
 sys.path.insert(0,str(ROOT/'experiments/b333_g2_reader/runtime'));sys.path.insert(0,str(HERE/'upstream'))
 import config.config as cfg
 cfg.LLM_BASE_URL=endpoint+'/v1';cfg.LLM_API_KEY='EMPTY';cfg.EMBED_BASE_URL=embed_endpoint+'/v1';cfg.EMBED_API_KEY='EMPTY';cfg.MODELS['chat']='scope-generator';cfg.MODELS['embed']='BAAI/bge-base-en-v1.5';cfg.MEMORY_SYSTEMS_DIR=str(HERE/'memories');cfg.PDF_TMP_DIR=str(HERE/'pdf_tmp');cfg.DATASETS=json.loads((HERE/'DATASET_PATHS.json').read_text())
 # The release references this embedding client without initializing it.
 # Bind the explicitly configured local service; leave upstream source unchanged.
 import prebuild.amem_new as native_builder
 from openai import AsyncOpenAI
 native_builder.embed_aclient=AsyncOpenAI(api_key=cfg.EMBED_API_KEY,base_url=cfg.EMBED_BASE_URL)
 return cfg

BUILD_LOOP=None
def build_one(row):
 global BUILD_LOOP
 from prebuild.amem_new import construct_memory
 ready=HERE/'graph_ready'/stem(row)
 with (HERE/'graph_locks'/(stem(row)+'.lock')).open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if ready.exists():return
  if BUILD_LOOP is None:BUILD_LOOP=asyncio.new_event_loop()
  start=time.perf_counter();memory=BUILD_LOOP.run_until_complete(construct_memory(row['id'],evolve_iters=3,window_size=3));assert memory.memories
  # The original build_samples creates this report folder after prebuilding.
  (HERE/'memories'/row['id']).mkdir(exist_ok=True)
  atomic(ready,dict(id=row['id'],nodes=len(memory.memories),seconds=time.perf_counter()-start,source_only=True,author_core_unchanged=True,job=os.environ.get('SLURM_JOB_ID')))

def answer_one(row,repeat):
 from agent_search.pred_kw import DAGPred
 folder=HERE/'author_traces'/row['id']/('repeat_'+str(repeat));folder.mkdir(parents=True,exist_ok=True)
 args=SimpleNamespace(save_dir=str(folder),model='scope-generator',n_proc=1,top_k=5,num_runs=1,use_dag=True,method='dag',rag=1,self_refine=False,judge_use=False,debug=True,top_k_text_kw=3,top_k_image_kw=3,keyword_modality='all',keyword=True)
 # Required logging fields are empty placeholders, never reference answers/labels.
 item=dict(_id=row['id'],question=row['question'],answer='',judge='');output=io.StringIO();start=time.perf_counter();failure=None;result={}
 try:
  DAGPred(args).get_pred_dag([item],args,output,process_id=0,run_idx=repeat)
  values=[json.loads(l) for l in output.getvalue().splitlines() if l.strip()];assert len(values)==1;result=values[0]
 except Exception:
  failure=traceback.format_exc();atomic(folder/'FAILURE.json',dict(error=failure,id=row['id']))
 # Score the author's parsed answer exactly; keep unparsed text only for diagnostics.
 answer=(result.get('pred') or '') if not failure else ''
 return dict(answer=answer,wall_seconds=time.perf_counter()-start,original_author_process_time=result.get('process_time'),usage=result.get('usage',{}),raw_response=result.get('response'),native_prediction=result.get('pred'),output_parse_failed=bool(result.get('response') and not result.get('pred')),native_failure=failure,upstream_core_unchanged=True,no_online_reference_or_teacher=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['smoke','graphs','full','pipeline']);p.add_argument('--task',type=int,required=True);p.add_argument('--worker',type=int,required=True);p.add_argument('--endpoint',required=True);p.add_argument('--embed-endpoint',required=True);a=p.parse_args();configure(a.endpoint,a.embed_endpoint)
 rows=read(HERE/('SMOKE_INPUTS.jsonl' if a.phase=='smoke' else 'INPUTS.jsonl'));rows=rows[a.worker::4] if a.phase=='smoke' else rows[4*a.task+a.worker::192]
 for row in rows:
  if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-300:break
  if a.phase in ['smoke','graphs','pipeline']:build_one(row)
  if a.phase=='graphs':continue
  target=HERE/('smoke' if a.phase=='smoke' else 'full/'+FAMILY)/stem(row)
  with (HERE/'qa_locks'/(stem(row)+'.lock')).open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   if target.exists():continue
   if a.phase in ['full','pipeline']:
    assert (HERE/'graph_ready'/stem(row)).exists()
   modes={}
   for i,key in enumerate(METHODS):
    part=HERE/'online_parts'/row['id']/(key+'.json')
    if a.phase!='smoke' and part.exists():
     saved=json.loads(part.read_text());assert saved['id']==row['id'] and saved['method']==key
     modes[key]=saved['mode']
    else:
     modes[key]=answer_one(row,i)
     if a.phase!='smoke':atomic(part,dict(id=row['id'],method=key,mode=modes[key]))
   atomic(target,dict(id=row['id'],dataset=row['dataset'],family=FAMILY,complete=True,modes=modes,job=os.environ.get('SLURM_JOB_ID'),no_online_reference_or_teacher=True))
   if a.phase=='smoke':assert any(v['answer'].strip() for v in modes.values()),'All native smoke repetitions failed; inspect author traces.'
   print(json.dumps(dict(phase=a.phase,id=row['id'],complete=True)),flush=True)
if __name__=='__main__':main()
