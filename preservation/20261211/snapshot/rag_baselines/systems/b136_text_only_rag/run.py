"""Single-call textual RAG using the frozen original-question BM25 top five."""
import argparse,concurrent.futures,hashlib,json,time
from pathlib import Path
import requests
from systems.b23_evidence_family_sft.run import SYSTEM as VISUAL_SYSTEM
from systems.b126_b116_text_supplement.run import atomic,load,metrics
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b136_text_only_rag'
SYSTEM=VISUAL_SYSTEM.replace('document-page images','retrieved document text chunks').replace('page or pages','chunk or chunks')

def prepare():
 models={}
 for rel in ['b130_qwen_family_base','b131_multifamily_base']:
  models.update(json.loads((ROOT/'experiments'/rel/'MODELS.json').read_text()))
 for size in [4,9]:models[f'q35_{size}b']={'label':f'Qwen3.5-{size}B','path':str(ROOT.parent/f'models/Qwen-Qwen3.5-{size}B')}
 for f,label,path in [('q3','Qwen3-VL-2B','Qwen-Qwen3-VL-2B-Instruct'),('q35','Qwen3.5-2B','Qwen-Qwen3.5-2B')]:models[f]={'label':label,'path':str(ROOT.parent/'models'/path)}
 for f in ['q3','q35']:
  path=ROOT/'eval_packets/b40_b47_b79_b80_frontier_eval_20261020/models_deploy/b47' if f=='q3' else ROOT/'training_packets/qwen35_b40_b47_optimized_20261022/outputs/delta16_base/b47/raw_merged'
  models[f+'_b47']={'label':models[f]['label']+' (B47 trained)','path':str(path),'trained':True}
 models=dict(sorted(models.items()));assert len(models)==14
 for f,m in models.items():
  assert (Path(m['path'])/'config.json').exists(),m
  m['dtype']='bfloat16' if f in ['smolvlm2_22b','ministral3_3b','gemma3_4b','gemma4_e4b','internvl35_4b'] else 'float16'
 atomic(EXP/'MODELS.json',models)
 source=[json.loads(l) for l in (ROOT/'experiments/b104_visdom_reader_2271/data/full2271_diagnostic.jsonl').open()]
 ret={r['id']:r for p in (ROOT/'experiments/b109_visdom_b47_generic_2271/retrieval').glob('*/retrieval.jsonl') for l in p.open() for r in [json.loads(l)]}
 assert len(source)==len(ret)==2271
 rows=[]
 for r in source:
  q=r['question_id'];v=ret[q];assert r['question']==v['question'] and len(v['chunks'])==5
  rows.append({'id':q,'question':r['question'],'dataset':r['dataset'],'chunks':v['chunks']})
 (EXP/'data/questions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
 (EXP/'PROMPT.txt').write_text(SYSTEM+'\n')
 atomic(EXP/'MANIFEST.json',{'questions':2271,'models':models,'model_count':14,'predictions':14*2271,'system':'Text-only RAG','roles':'original question -> frozen BM25 top5 -> one direct answer call; no images, SEARCH, grounding, draft, or fusion','answer_tokens':256,'visual_direct_reference_tokens':256,'temperature':0,'thinking':False,'instruction':'same direct visual baseline instruction with modality and page/chunk terminology changed','system_prompt_sha256':hashlib.sha256(SYSTEM.encode()).hexdigest(),'retrieval_source':'experiments/b109_visdom_b47_generic_2271/retrieval/*/retrieval.jsonl','question_data_sha256':hashlib.sha256((EXP/'data/questions.jsonl').read_bytes()).hexdigest(),'reference_used_by_generation':False,'judge':'frozen Qwen3.5-27B; unchanged rubric'})
 print(json.dumps({'models':list(models),'questions':len(rows),'predictions':len(models)*len(rows)}),flush=True)

def generate(a):
 rows=[json.loads(l) for l in (EXP/'data/questions.jsonl').open()][a.shard_index::a.num_shards]
 def one(r):
  stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=EXP/'evaluation'/a.family/'records'/stem
  if dest.exists():return
  context='\n\n'.join('Chunk {} | document {} | index {}:\n{}'.format(i+1,c['document'],c['rank_in_document'],c['text']) for i,c in enumerate(r['chunks']))
  user='Question: '+r['question']+'\n\nRetrieved text chunks:\n'+context
  payload={'model':'runner','messages':[{'role':'system','content':SYSTEM},{'role':'user','content':user}],'temperature':0,'max_tokens':256}
  if a.family!='ministral3_3b':payload['chat_template_kwargs']={'enable_thinking':False}
  start=time.perf_counter()
  for attempt in range(5):
   response=requests.post(a.endpoint,json=payload,timeout=900)
   if response.ok:break
   if response.status_code==400:raise RuntimeError(response.text[:2000])
   if attempt==4:response.raise_for_status()
   time.sleep(2**attempt)
  v=response.json();c=v['choices'][0];raw=(c['message']['content'] or '').strip()
  atomic(dest,{'id':r['id'],'question':r['question'],'dataset':r['dataset'],'answer':raw,'response':raw,'family':a.family,'system':'Text-only RAG','source_chunks_sha256':hashlib.sha256(context.encode()).hexdigest(),'retrieved_chunks':r['chunks'],'reference_used_by_generation':False,'images_used':False,'generation':{'max_tokens':256,'finish_reason':c.get('finish_reason'),'usage':v.get('usage',{}),'latency_seconds':time.perf_counter()-start}})
  print(json.dumps({'id':r['id'],'family':a.family,'empty':not bool(raw)}),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(one,rows))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','generate']);p.add_argument('--family');p.add_argument('--endpoint');p.add_argument('--shard-index',type=int);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args()
 prepare() if a.action=='prepare' else generate(a)
