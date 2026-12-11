"""Matched actual full-DAG execution, not cached-stage cost addition."""
import argparse,hashlib,json,os,random,socket,time
from pathlib import Path
from systems.b184_ground_evidence_boundary.runtime import Pair,run
from systems.b178_solver_prefill_value.data import ROOT,SOURCE
from systems.b177_role_boundary_pipeline.run import evidence_only
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import bm
HERE=ROOT/'experiments/b184_ground_evidence_boundary'


def main():
    p=argparse.ArgumentParser();p.add_argument('--family',default='q35');p.add_argument('--model',required=True);p.add_argument('--gpus',required=True)
    p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=4);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    rows=read(SOURCE/'splits/calibration/generation.jsonl')
    if a.smoke:
        rows=[r for s in sorted({r['stratum'] for r in rows}) for r in sorted([r for r in rows if r['stratum']==s],
            key=lambda r:hashlib.sha256(('field-smoke184'+r['id']).encode()).hexdigest())[:4]]
    rank={r['id']:i for i,r in enumerate(sorted(rows,key=lambda r:hashlib.sha256(('field-balance184'+r['id']).encode()).hexdigest()))}
    half=len(rows)//2;rows=rows[a.shard_index::a.num_shards]
    bm.CHUNKS=SOURCE/'splits/calibration/corpus';index=bm.BM25('all');pair=Pair(a.family,a.model,list(map(int,a.gpus.split(','))))
    folder=HERE/('integrated_smoke' if a.smoke else 'calibration_serving')/a.family
    try:
        for actor in [0,1]:pair.send(actor,'','Reply OK.',cap=1)
        for actor in [0,1]:pair.recv(actor,'excluded_warmup',[])
        for row in rows:
            if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
            stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=folder/(stem+'.json')
            if dest.exists():continue
            assert index.retrieve(row['question'])==row['original_chunks']
            for page in row['candidate_pages']:assert hashlib.sha256(Path(page['path']).read_bytes()).hexdigest()==page['sha256']
            order=['always_reference','evidence_boundary']
            if rank[row['id']]>=half:order.reverse()
            warm={};values={}
            for phase in ['warm','measured']:
                for mode in order:
                    v=run(pair,row,index,mode);v['provenance']=dict(job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),gpu_masks=pair.masks)
                    (warm if phase=='warm' else values)[mode]=v
            old=json.loads((ROOT/'experiments/b158_native_continuation_value/reference'/a.family/(stem+'.json')).read_text())['reference']
            traces={mode:{v['stage']:v for v in value['trace']} for mode,value in values.items()}
            checks=dict(reference_answer_parity=values['always_reference']['answer']==old['answer'],
                exact_textual_evidence_prefix=evidence_only(traces['always_reference']['text']['answer'])==traces['evidence_boundary']['text']['answer'],
                unchanged_other_reader_outputs=all(traces['always_reference'][k]['answer']==traces['evidence_boundary'][k]['answer'] for k in ['prefix','search','locate','ground']),
                warmup_answer_parity=all(warm[k]['answer']==v['answer'] for k,v in values.items()))
            atomic(dest,dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],modes=values,checks=checks,order=order,
                excluded_query_shape_warmup_gpu_seconds={k:v['gpu_seconds'] for k,v in warm.items()},smoke=a.smoke,confirmation_used=False,
                scope='Actual parallel full programs; identical query-shape warmup and balanced primary ordering; independent response quality must be graded.'))
            assert all(checks.values()),(row['id'],checks)
            print(json.dumps(dict(id=row['id'],checks=checks)),flush=True)
    finally:pair.close()


if __name__=='__main__':main()
