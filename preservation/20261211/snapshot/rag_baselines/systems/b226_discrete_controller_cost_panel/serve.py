"""Matched timing of three-call parallel grounding and the five-call reference.

No learned gate, no extra pages, no planner output in the fused graph. The
grounding and preserving-solver prompts are unchanged from the reference.
"""
import argparse,hashlib,json,os,random,socket,time
from pathlib import Path
from multiprocessing.connection import wait
from systems.b214_calibrated_discrete_controller.runtime import Pair,execute as controller_execute
from systems.b194_joint_reuse_value.runtime import execute as reference
from systems.b183_joint_cheap_control.run import VISUAL_PRIORITY
from systems.b139_shared_prefix_controller.run import PROMPTS,BASE_SYSTEM,context,answer,bm
from systems.b156_native_source_clean_policy.native import read,atomic,retrieve_chunks
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b226_discrete_controller_cost_panel';SOURCE=ROOT/'experiments/b156_native_source_clean_policy'


def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--gpus',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=2);p.add_argument('--smoke',action='store_true');p.add_argument('--split',default='calibration');a=p.parse_args()
    assert a.split=='calibration','Fresh confirmation requires a separate freeze and launcher.'
    cfg=json.loads((HERE/'CONFIG.json').read_text())['families'][a.family];rows=read(SOURCE/'splits/calibration/generation.jsonl')
    ranks={r['id']:i for i,r in enumerate(sorted(rows,key=lambda r:hashlib.sha256(('discrete214-order'+r['id']).encode()).hexdigest()))}
    if a.smoke:rows=sorted(rows,key=lambda r:hashlib.sha256(('discrete226-cost-panel'+r['id']).encode()).hexdigest())[:32]
    rows=sorted(rows,key=lambda r:hashlib.sha256(('discrete214-shard'+r['id']).encode()).hexdigest())[a.shard_index::a.num_shards]
    bm.CHUNKS=SOURCE/'splits/calibration/corpus';index=bm.BM25('all');pair=Pair(a.family,a.model,list(map(int,a.gpus.split(','))),cfg)
    try:
        for actor in [0,1]:pair.send(actor,'','Reply OK.',cap=1)
        for actor in [0,1]:pair.recv(actor,'excluded_warmup',[])
        for row in rows:
            if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-120:return
            name=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/('smoke' if a.smoke else 'calibration')/a.family/name
            if dest.exists():continue
            modes=['joint','reference','adaptive'];random.Random('discrete214-modes'+row['id']).shuffle(modes)
            if (modes.index('reference')<modes.index('adaptive'))!=(ranks[row['id']]<64):
                i,j=modes.index('reference'),modes.index('adaptive');modes[i],modes[j]=modes[j],modes[i]
            warm={};values={}
            for phase in ['warmup','measured']:
                for mode in modes:
                    v=controller_execute(pair,row,index,mode);v['measurement_provenance']=dict(job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),gpu_masks=pair.masks);(warm if phase=='warmup' else values)[mode]=v
            old=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/calibration'/a.family/name).read_text())
            checks=dict(warmup_answer_parity=all(warm[k]['answer']==v['answer'] for k,v in values.items()),
                joint_cached_parity=values['joint']['answer']==old['joint_answer'],reference_cached_parity=values['reference']['answer']==(old['reference_answer'] if old['reference_answer'].strip() else old['joint_answer']),
                same_joint_prefix=values['adaptive']['joint_answer']==values['joint']['answer'],valid_call_count=len(values['adaptive']['trace']) in [3,5],
                all_caps512=all(v['max_tokens']<=512 for m in values.values() for v in m['trace']))
            known=json.loads((ROOT/'experiments/b211_discrete_preserving_readout/records'/a.family/name).read_text()); cached=json.loads((ROOT/'experiments/b209_calibrated_page_budget/records'/a.family/name).read_text()); expected_refined=cached['arms']['selected']['answer'].strip() or cached['joint_answer']; expected=expected_refined if known['score']>cfg['discrete_threshold'] and not known['identical_guard'] else cached['joint_answer']; checks['cached_refinement_parity']=values['adaptive']['refined_answer']==expected_refined; checks['cached_discrete_answer_parity']=values['adaptive']['answer']==expected; checks['cached_comparator_score_parity']=values['adaptive']['discrete_score'] is None or abs(values['adaptive']['discrete_score']-known['score'])<1e-6
            atomic(dest,dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],modes=values,checks=checks,order=modes,smoke=a.smoke,confirmation_used=False,
                scope='Warmed active generation GPU intervals and response latency, two resident reader replicas, not billed allocation/energy/cold startup/continuous-batch throughput.'))
            assert all(checks.values()),checks
            print(json.dumps(dict(id=row['id'],family=a.family,checks=checks)),flush=True)
    finally:pair.close()

if __name__=='__main__':main()
