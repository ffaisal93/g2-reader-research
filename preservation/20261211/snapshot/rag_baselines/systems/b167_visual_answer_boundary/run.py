"""FIT-only visual counterpart to the answer-boundary text pilot."""
import argparse,hashlib,json,time,random,os
from systems.b160_answer_first_pilot.run import reserve,answer_first,ROOT,SOURCE
from systems.b139_shared_prefix_controller.run import reader_prompt,GENERIC_QA_PROMPT,extract_sections
from systems.b156_native_source_clean_policy.native import atomic
from systems.b162_answer_boundary_pilot.run import boundary_call
HERE=ROOT/'experiments/b167_visual_answer_boundary'

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args()
    from systems.b138_state_aware_cascade.runner import Reader
    rows=reserve()[a.shard_index::8];reader=None
    for r in rows:
        stem=hashlib.sha256(r['id'].encode()).hexdigest();dest=HERE/'records'/a.family/(stem+'.json')
        if dest.exists():continue
        if time.time()>=float(os.environ.get('PILOT_DEADLINE_UNIX','inf')):break
        if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
        prompt=reader_prompt(r['question'],GENERIC_QA_PROMPT,'visual');revised=answer_first(prompt)
        modes=['baseline','answer_first','answer_boundary'];random.Random('boundary-balanced-v2'+r['id']).shuffle(modes)
        arms={};warmup={}
        for phase in ['excluded_shape_warmup','measured']:
            for mode in modes:
                tick=time.perf_counter()
                value=boundary_call(reader,revised,pages=r['candidate_pages']) if mode=='answer_boundary' else reader.generate('',prompt if mode=='baseline' else revised,pages=r['candidate_pages'],cap=512)[0]
                value=dict(generation=value,answer=extract_sections(value['answer'])['Answer'],response_seconds=time.perf_counter()-tick)
                (warmup if phase=='excluded_shape_warmup' else arms)[mode]=value
        cached=None
        if a.family!='q35':
            old=json.loads((SOURCE/'prefix/fit'/a.family/(stem+'.json')).read_text())
            cached=old['draft']==arms['baseline']['answer']
            assert cached,('Original visual answer differs from frozen cache',r['id'])
        atomic(dest,dict(id=r['id'],family=a.family,question=r['question'],stratum=r['stratum'],source_group_id=r['source_group_id'],
            arms=arms,order=modes,fit_only=True,reference_used_by_generation=False,
            cached_original_visual_answer_parity=cached,all_arms_use_same_five_visual_bitmaps=True,
            hard_output_cap=512,all_three_modes_measured_on_same_replica=True,stop_overhead_included=True,
            timing_protocol='All methods warmed on the same question, then measured in an independent hash-shuffled order; steady-state intervals, not cold-start or allocated billing.',
            excluded_warmup_gpu_seconds={m:warmup[m]['generation']['generation_gpu_seconds'] for m in modes},
            warmup_answer_parity={m:warmup[m]['answer']==arms[m]['answer'] for m in modes},
            answer_boundary_preserves_full_answer=arms['answer_boundary']['answer']==arms['answer_first']['answer']))
        print(json.dumps(dict(family=a.family,id=r['id'],matched_modes_complete=True)),flush=True)

if __name__=='__main__':main()
