"""Execution-only confirmation: same frozen policy, eager versus lazy SEARCH.

Every48-question cohort member is included. No quality fitting, teacher calls,
threshold changes or outcome-selected timing panel. Expected B318 values enter
only after all actual modes finish.
"""
import argparse,hashlib,itertools,json,os,socket,time
import numpy as np
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b319_lazy_search_serving.serve import Pair,Original,HERE
def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=16);a=p.parse_args();source=ROOT/'experiments/b318_fresh_adaptive_confirmation';rows=read(source/'INPUTS.jsonl');rows.sort(key=lambda r:hashlib.sha256(('319fresh-order'+r['id']).encode()).hexdigest());folder=HERE/'serving/fresh318'/a.family;assigned=rows[a.shard_index::a.num_shards]
    if all((folder/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in assigned):return
    pair=Pair(a.family,a.model)
    def execute(row,mode):return pair.execute(row,'adaptive') if mode=='lazy' else Original.execute(pair,row,'adaptive' if mode=='eager' else 'reference')
    split=json.loads((ROOT/'experiments/b292_trained_source_critic/CALIBRATION_SPLIT.json').read_text());warm=[r for r in read(ROOT/'experiments/b292_trained_source_critic/data'/(a.family+'.jsonl')) if r['id'] in split['selection_ids']][a.shard_index];wr={k:warm[k] for k in ['question','candidate_pages','policy_chunks']}
    for mode in ['reference','eager','lazy']:execute(wr,mode)
    orders=list(itertools.permutations(['reference','eager','lazy']))
    for index in range(a.shard_index,len(rows),a.num_shards):
        r=rows[index];stem=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=folder/stem
        if dest.exists():continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-100:break
        row={k:r[k] for k in ['question','candidate_pages','policy_chunks']};order=orders[index%6];modes={k:execute(row,k) for k in order}
        # No source identities, cached answers or labels enter execute().
        old=json.loads((source/'records'/a.family/stem).read_text());assert old['complete'];assert old['input_sha256']==hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();checks=dict(reference_answer_exact=modes['reference']['answer']==old['answers']['refined']);expected={v['stage']:v['answer'] for v in old['reference']['trace']};expected['text']=old['answers']['text'];errors={}
        for mode in ['reference','eager','lazy']:
            if mode!='reference':
                checks[mode+'_answer_exact']=modes[mode]['answer']==old['answers']['adaptive'];checks[mode+'_route_exact']=modes[mode]['route']==old['adaptive']['route'];checks[mode+'_expansion_exact']=modes[mode]['refinement_executed']==old['adaptive']['refinement_executed']
                for k,v in modes[mode]['scores'].items():
                    original=old['adaptive']['scores'][str(k)];error=max(float(np.max(np.abs(np.array(v['quality_probabilities'])-original['quality_probabilities']))),abs(v['ranking_score']-original['ranking_score']));errors[mode+'_'+str(k)]=error;checks[mode+'_source_score_'+str(k)]=bool(error<1e-5)
            for v in modes[mode]['trace']:
                v.pop('hidden',None)
                if v['stage'] in expected:checks[mode+'_'+v['stage']+'_exact']=v['answer']==expected[v['stage']]
        value=dict(id=r['id'],family=a.family,order=order,modes=modes,checks=checks,numerical_errors=errors,host=socket.gethostname(),job=os.environ.get('SLURM_JOB_ID'),quality_policy_unchanged=True,expected_values_consulted_only_after_actual_execution=True,all_attempted_normal_serving_work_in_timing=True,warmup_and_cold_load_excluded=True,no_graph_replay=True,no_new_teacher_or_policy_fit=True);atomic(dest,value);assert all(checks.values()),checks;print(json.dumps(dict(id=r['id'],family=a.family,all_checks_pass=True)),flush=True)
    pair.pool.shutdown()
if __name__=='__main__':main()
