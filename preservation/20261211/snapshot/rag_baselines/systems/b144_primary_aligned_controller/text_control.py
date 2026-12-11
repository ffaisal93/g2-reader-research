"""Single-call text-only RAG control, using the same source-only BM25 corpus."""
import argparse,hashlib,json,time
from systems.b139_shared_prefix_controller.run import ROOT,EXP,Reader,bm,context,atomic
from systems.b136_text_only_rag.run import SYSTEM
HERE=ROOT/'experiments/b144_primary_aligned_controller'
def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args()
    rows=list(map(json.loads,(HERE/'data/test/generation.jsonl').read_text().splitlines()));rows=sorted(rows,key=lambda r:hashlib.sha256(('text-control-v1'+r['id']).encode()).hexdigest());rows=[r for n,r in enumerate(rows) if n%a.num_shards==a.shard_index]
    bm.CHUNKS=EXP/'natural_transfer/corpus';index=bm.BM25('all');reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
    for r in rows:
        path=HERE/'confirmation/text_control'/a.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
        if path.exists():continue
        start=time.perf_counter();chunks=index.retrieve(r['question']);user='Question: '+r['question']+'\n\nRetrieved text chunks:\n'+context(chunks);value,_,_=reader.generate(SYSTEM,user,cap=512);elapsed=time.perf_counter()-start
        atomic(path,{'id':r['id'],'family':a.family,'answer':value['answer'].strip(),'response_seconds':elapsed,'answer_ready_seconds':elapsed,'gpu_seconds':value['generation_gpu_seconds'],'calls_started':1,'gate_seconds':0.,'active_gpu_replicas':1,'trace':[{'stage':'text_only',**value}],'source_chunks':chunks,'images_used':False,'references_used':False,'text_tokens':512,'warmup_excluded':True});print(json.dumps({'id':r['id'],'done':True}),flush=True)
if __name__=='__main__':main()
