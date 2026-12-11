"""Matched first-reader-only control: same prompt and cap, no head or branch."""
import argparse,hashlib,json,time
from systems.b139_shared_prefix_controller.run import ROOT,EXP,Reader,DIRECT,reader_prompt,GENERIC_QA_PROMPT,extract_sections,atomic
HERE=ROOT/'experiments/b143_clean_adaptive_controller'
def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args()
    ready=json.loads((HERE/'frozen/READY.json').read_text());profile=ready['models'][a.family]['profile'];visual=profile=='fusion';blocked=set(json.loads((HERE/'DATA_EXCLUSIONS.json').read_text())['excluded_transfer_ids'])
    rows=[r for r in map(json.loads,(EXP/'natural_transfer/generation.jsonl').read_text().splitlines()) if r['id'] not in blocked];rows=sorted(rows,key=lambda r:hashlib.sha256(('matched-static-v1'+r['id']).encode()).hexdigest());rows=[r for n,r in enumerate(rows) if n%a.num_shards==a.shard_index];reader=Reader(a.family,a.model)
    for pages in [rows[0]['candidate_pages'],None]:reader.generate('','Reply OK.',pages=pages,cap=1)
    for r in rows:
        dest=HERE/'confirmation/static'/a.family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')
        if dest.exists():continue
        start=time.perf_counter();system='' if visual else DIRECT;user=reader_prompt(r['question'],GENERIC_QA_PROMPT,'visual') if visual else 'Question: '+r['question'];value,_,_=reader.generate(system,user,r['candidate_pages'],512 if visual else 256);text=extract_sections(value['answer'])['Answer'] if visual else value['answer'];elapsed=time.perf_counter()-start
        atomic(dest,{'id':r['id'],'family':a.family,'answer':text.strip(),'profile':profile,'prefix':'visual' if visual else 'direct','response_seconds':elapsed,'answer_ready_seconds':elapsed,'gpu_seconds':value['generation_gpu_seconds'],'calls_started':1,'gate_seconds':0.,'trace':[{'stage':'prefix',**value}],'active_gpu_replicas':1,'features_extracted':False,'warmup_excluded':True,'references_used':False});print(json.dumps({'id':r['id'],'done':True}),flush=True)
if __name__=='__main__':main()
