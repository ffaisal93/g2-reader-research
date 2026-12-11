"""Integrated matched generation, including a bounded mechanical smoke."""
import argparse,hashlib,json,os,random,socket,time
from pathlib import Path
from systems.b178_solver_prefill_value.data import SOURCE,ROOT
HERE=ROOT/'experiments/b186_marginal_metric_value'
from systems.b186_marginal_metric_value.runtime import Pair,execute
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import bm,DIRECT,reader_prompt,GENERIC_QA_PROMPT,extract_sections,context
from systems.b160_answer_first_pilot.run import answer_first

MODES=['always_reference','adaptive','root_only','cheap_text']


def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--gpus',required=True)
    p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=4);p.add_argument('--smoke',action='store_true');p.add_argument('--pending-ids');p.add_argument('--split',choices=['calibration','confirmation'],default='calibration');a=p.parse_args()
    headpath=HERE/'calibrated'/a.family/'selected.json';head=json.loads(headpath.read_text());rows=read(SOURCE/'splits'/a.split/'generation.jsonl')
    if a.split=='confirmation':
        assert not a.smoke
        freeze=json.loads((HERE/'frozen/FINAL_FREEZE.json').read_text())
        assert hashlib.sha256(headpath.read_bytes()).hexdigest()==freeze['head_sha256']
        assert hashlib.sha256((SOURCE/'splits/confirmation/generation.jsonl').read_bytes()).hexdigest()==freeze['confirmation_inputs_sha256']
        for path,digest in freeze['code_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
    if a.smoke:
        subsets={True:[],False:[]}
        for row in rows:
            gate=json.loads((HERE/'calibration'/a.family/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json')).read_text())
            subsets[gate['accepted']].append(row)
        assert all(len(v)>=4 for v in subsets.values())
        rows=[]
        for accept,values in subsets.items():
            rows.extend(sorted(values,key=lambda r:hashlib.sha256(('integrated-smoke178'+r['id']).encode()).hexdigest())[:4])
        # Every pair gets one predicted keep and one predicted continuation.
        rows=[rows[a.shard_index],rows[4+a.shard_index]]
    rank={r['id']:i for i,r in enumerate(sorted(rows,key=lambda r:hashlib.sha256(('balanced178'+r['id']).encode()).hexdigest()))}
    half=len(rows)//2
    if not a.smoke:
        pending=set(json.loads(Path(a.pending_ids).read_text())) if a.pending_ids else None
        rows=sorted([r for r in rows if pending is None or r['id'] in pending],key=lambda r:hashlib.sha256(('serve178'+r['id']).encode()).hexdigest())[a.shard_index::a.num_shards]
    scope='integrated_smoke' if a.smoke else a.split+'_serving'
    folder=HERE/scope/a.family;bm.CHUNKS=SOURCE/'splits'/a.split/'corpus';index=bm.BM25('all')
    pair=Pair(a.family,a.model,list(map(int,a.gpus.split(','))),headpath)
    try:
        for actor in [0,1]:pair.send(actor,'','Reply OK.',cap=1)
        for actor in [0,1]:pair.recv(actor,'excluded_warmup',[])
        for row in rows:
            if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
            stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=folder/(stem+'.json')
            if dest.exists():continue
            assert index.retrieve(row['question'])==row['original_chunks']
            for page in row['candidate_pages']:assert hashlib.sha256(Path(page['path']).read_bytes()).hexdigest()==page['sha256']
            modes=list(MODES);random.Random('prefill-method-order178'+row['id']).shuffle(modes)
            ia,ib=modes.index('always_reference'),modes.index('adaptive')
            if (ia<ib)!=(rank[row['id']]<half):modes[ia],modes[ib]=modes[ib],modes[ia]
            progress=folder/'progress'/(stem+'.json');warmup={};values={}
            digest=hashlib.sha256(headpath.read_bytes()).hexdigest()
            if progress.exists():
                prior=json.loads(progress.read_text());assert prior['head_sha256']==digest
                values=prior['modes'];warmup=prior['warmup']
                # Never assemble a primary cost pair from different replicas.
                if ('always_reference' in values)!=('adaptive' in values):
                    for k in ['always_reference','adaptive']:values.pop(k,None);warmup.pop(k,None)
            active=[k for k in modes if k not in values]
            for phase in ['warmup','measured']:
                for mode in active:
                    if mode in ['always_reference','adaptive']:value=execute(pair,head,row,index,mode)
                    else:
                        pair.capture=False;tick=time.perf_counter();trace=[]
                        if mode=='root_only':
                            system=DIRECT if a.family=='q35' else ''
                            user='Question: '+row['question'] if a.family=='q35' else reader_prompt(row['question'],GENERIC_QA_PROMPT,'visual')
                            pair.send(0,system,user,row['candidate_pages'],256 if a.family=='q35' else 512)
                        else:pair.send_cheap_text(0,answer_first(reader_prompt(row['question'],GENERIC_QA_PROMPT,'text',context(row['original_chunks']))))
                        raw=pair.recv(0,mode,trace)[0]
                        final=raw if mode=='root_only' and a.family=='q35' else extract_sections(raw)['Answer']
                        value=dict(answer=final,gpu_seconds=sum(v['generation_gpu_seconds'] for v in trace),response_seconds=time.perf_counter()-tick,trace=trace,calls_started=1)
                    value['measurement_provenance']=dict(job=os.environ.get('SLURM_JOB_ID'),host=socket.gethostname(),gpu_masks=pair.masks)
                    (warmup if phase=='warmup' else values)[mode]=value
                    if phase=='measured':
                        atomic(progress,dict(head_sha256=digest,modes=values,warmup=warmup))
                        if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90 and any(k not in values for k in modes):return
            actual=values['adaptive'];accepted=actual['exit_stage']=='early_direct'
            check=dict(rejected_answer_parity=accepted or actual['answer']==values['always_reference']['answer'],
                warmup_answer_parity=all(warmup[k]['answer']==v['answer'] for k,v in values.items()),
                primary_cost_pair_same_replica=values['always_reference']['measurement_provenance']==actual['measurement_provenance'])
            if a.split=='calibration':
                baseline=json.loads((ROOT/'experiments/b158_native_continuation_value/reference'/a.family/(stem+'.json')).read_text())['reference']
                expected=json.loads((HERE/'calibration'/a.family/(stem+'.json')).read_text())
                check.update(action_parity=accepted==expected['accepted'],reference_exact_answer_parity=values['always_reference']['answer']==baseline['answer'])
                from systems.b179_visual_decoder_value.train import vector
                feature_path=ROOT/'experiments/b179_visual_decoder_value/states/calibration'/a.family/(stem+'.npz')
                expected_hash=hashlib.sha256(vector(feature_path,head['feature_set']).tobytes()).hexdigest()
                policies=[v for v in actual['trace'] if v.get('classification_forward_only')]
                prefix=json.loads((SOURCE/'prefix/calibration'/a.family/(stem+'.json')).read_text())['draft']
                check.update(actual_visual_feature_parity=len(policies)==1 and policies[0]['feature_sha256']==expected_hash,root_draft_exact_parity=actual['first_answer']==prefix)
            else:
                check['action_warmup_parity']=(warmup['adaptive']['exit_stage']=='late_solver_prefill')==accepted
            atomic(dest,dict(id=row['id'],family=a.family,source_group_id=row['source_group_id'],modes=values,order=modes,checks=check,
                accepted=accepted,excluded_query_shape_warmup_gpu_seconds={k:v['gpu_seconds'] for k,v in warmup.items()},
                head_sha256=hashlib.sha256(headpath.read_bytes()).hexdigest(),smoke=a.smoke,confirmation_used=a.split=='confirmation',
                scope='All four methods warmed on this query; independently shuffled timed order. Integrated measured calls, not additive forecasts. Smoke is mechanical validation only.'))
            assert all(check.values()),(row['id'],check)
            progress.unlink(missing_ok=True)
            print(json.dumps(dict(family=a.family,id=row['id'],accepted=accepted,checks=check)),flush=True)
    finally:pair.close()


if __name__=='__main__':main()
