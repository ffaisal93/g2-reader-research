"""Matched timing of three-call parallel grounding and the five-call reference.

No learned gate, no extra pages, no planner output in the fused graph. The
grounding and preserving-solver prompts are unchanged from the reference.
"""
import argparse,hashlib,json,os,random,socket,time
from pathlib import Path
from multiprocessing.connection import wait
from systems.b191_joint_first_value.runtime import Pair
from systems.b194_joint_reuse_value.runtime import execute as reference
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,context,answer,bm
from systems.b156_native_source_clean_policy.native import read,atomic,retrieve_chunks
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b209_calibrated_page_budget';SOURCE=ROOT/'experiments/b156_native_source_clean_policy'

def execute(pair,row,index,mode):
    if mode!='fused':return reference(pair,row,index,'always_full' if mode=='reference' else 'always_joint')
    tick=time.perf_counter();chunks=index.retrieve(row['question']);scoped=retrieve_chunks(index,row['question'],{p['document_id'] for p in row['candidate_pages']});assert chunks==row['original_chunks'] and scoped==row['policy_chunks'];trace=[]
    user='Question: '+row['question']+'\n\nRetrieved supporting text chunks:\n'+context(scoped)
    pair.send(0,VISUAL_PRIORITY,user,row['candidate_pages'],512)
    k=json.loads((HERE/'FIT_SELECTED_PROFILE.json').read_text())['profile'][pair.family]['pages']
    pair.send(1,PROMPTS['ground'],'Question: '+row['question'],row['candidate_pages'][:k],320)
    running={0:'joint',1:'ground_all_five'};values={}
    while running:
        ready=wait([pair.conns[i] for i in running])
        for actor in list(running):
            if pair.conns[actor] in ready:
                stage=running.pop(actor);values[stage]=pair.recv(actor,stage,trace)[0]
    solver='Original question:\n'+row['question']+'\n\nDirect answer draft from images and supporting text:\n'+values['joint']+'\n\nGrounded visual evidence note:\n'+values['ground_all_five']
    pair.send(0,BASE_SYSTEM,solver,cap=512);raw=pair.recv(0,'preserving_solve',trace)[0];final=answer(raw)
    return dict(answer=(final if final.strip() else values['joint']).strip(),joint_answer=values['joint'],ground=values['ground_all_five'],
        gpu_seconds=sum(v['generation_gpu_seconds']+v.get('feature_gpu_seconds',0.) for v in trace),response_seconds=time.perf_counter()-tick,
        trace=trace,calls_started=3,image_presentations=5+k,online_teacher=False,extra_retrieved_pages=0,live_retrieval_included=True,
        same_ground_and_solver_prompts_as_reference=True,unused_search_and_locate_eliminated=True,all_caps_at_most512=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--gpus',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=2);p.add_argument('--smoke',action='store_true');p.add_argument('--split',default='calibration');a=p.parse_args()
    assert a.split=='calibration','Fresh confirmation requires a separate freeze and launcher.'
    cfg=json.loads((ROOT/'experiments/b194_joint_reuse_value/calibrated'/a.family/'selected.json').read_text());rows=read(SOURCE/'splits/calibration/generation.jsonl')
    ranks={r['id']:i for i,r in enumerate(sorted(rows,key=lambda r:hashlib.sha256(('ground-refine209-order'+r['id']).encode()).hexdigest()))}
    if a.smoke:rows=sorted(rows,key=lambda r:hashlib.sha256(('ground-refine209-smoke'+r['id']).encode()).hexdigest())[:4]
    rows=sorted(rows,key=lambda r:hashlib.sha256(('ground-refine209-shard'+r['id']).encode()).hexdigest())[a.shard_index::a.num_shards]
    bm.CHUNKS=SOURCE/'splits/calibration/corpus';index=bm.BM25('all');pair=Pair(a.family,a.model,list(map(int,a.gpus.split(','))),cfg)
    try:
        for actor in [0,1]:pair.send(actor,'','Reply OK.',cap=1)
        for actor in [0,1]:pair.recv(actor,'excluded_warmup',[])
        for row in rows:
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-120:return
            name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/('smoke' if a.smoke else 'calibration')/a.family/name
            if dest.exists():continue
            modes=['joint','reference','fused'];random.Random('ground-refine209-modes'+row['id']).shuffle(modes)
            if (modes.index('reference')<modes.index('fused'))!=(ranks[row['id']]<64):
                i,j=modes.index('reference'),modes.index('fused');modes[i],modes[j]=modes[j],modes[i]
            warm={};values={}
            for phase in ['warmup','measured']:
                for mode in modes:
                    v=execute(pair,row,index,mode);v['measurement_provenance']=dict(job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),gpu_masks=pair.masks);(warm if phase=='warmup' else values)[mode]=v
            old=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/a.family/name).read_text())
            checks=dict(warmup_answer_parity=all(warm[k]['answer']==v['answer'] for k,v in values.items()),
                joint_cached_parity=values['joint']['answer']==old['joint_answer'],reference_cached_parity=values['reference']['answer']==(old['reference_answer'] if old['reference_answer'].strip() else old['joint_answer']),
                same_joint_prefix=values['fused']['joint_answer']==values['joint']['answer'],three_call_fused=len(values['fused']['trace'])==3,
                all_caps512=all(v['max_tokens']<=512 for m in values.values() for v in m['trace']))
            atomic(dest,dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],modes=values,checks=checks,order=modes,smoke=a.smoke,confirmation_used=False,
                scope='Warmed active generation GPU intervals and response latency, two resident reader replicas, not billed allocation/energy/cold startup/continuous-batch throughput.'))
            assert all(checks.values()),checks
            print(json.dumps(dict(id=row['id'],family=a.family,checks=checks)),flush=True)
    finally:pair.close()

if __name__=='__main__':main()
