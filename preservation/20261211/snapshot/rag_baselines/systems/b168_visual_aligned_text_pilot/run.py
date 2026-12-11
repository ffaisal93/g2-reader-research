"""Fixed FIT panel: textual source alignment crossed with two reader formats."""
import argparse,hashlib,json,os,random,time
from systems.b160_answer_first_pilot.run import reserve,answer_first,ROOT,SOURCE
from systems.b164_cheap_first_native.collect import HERE as CHEAP
from systems.b139_shared_prefix_controller.run import context,reader_prompt,GENERIC_QA_PROMPT,extract_sections
from systems.b136_text_only_rag.run import SYSTEM as DIRECT_TEXT
from systems.b162_answer_boundary_pilot.run import boundary_call
from systems.b156_native_source_clean_policy.native import atomic
HERE=ROOT/'experiments/b168_visual_aligned_text_pilot'
ARMS=['global_boundary','aligned_boundary','global_direct','aligned_direct']

def prompts(row):
    # Only retrieved visual document IDs define the restriction. The outer
    # target document_id, references, and later answers are never consulted.
    allowed={p['document_id'] for p in row['candidate_pages']}
    assert row['policy_chunks'] and all(c['document_id'] in allowed for c in row['policy_chunks'])
    result={}
    for source,chunks in [('global',row['original_chunks']),('aligned',row['policy_chunks'])]:
        result[source+'_boundary']=('',answer_first(reader_prompt(row['question'],GENERIC_QA_PROMPT,'text',context(chunks))))
        result[source+'_direct']=(DIRECT_TEXT,'Question: '+row['question']+'\n\nRetrieved text chunks:\n'+context(chunks))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args()
    from systems.b138_state_aware_cascade.runner import Reader
    reader=None
    for row in reserve()[a.shard_index::8]:
        stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'records'/a.family/(stem+'.json')
        if dest.exists():continue
        if time.time()>=float(os.environ.get('PILOT_DEADLINE_UNIX','inf')):break
        if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
        specs=prompts(row);order=list(ARMS);random.Random('source-alignment-v1'+row['id']).shuffle(order);warmup={};arms={}
        for phase in ['excluded_shape_warmup','measured']:
            for arm in order:
                system,user=specs[arm];tick=time.perf_counter()
                value=boundary_call(reader,user) if arm.endswith('boundary') else reader.generate(system,user,cap=512)[0]
                answer=extract_sections(value['answer'])['Answer'] if arm.endswith('boundary') else value['answer'].strip()
                (warmup if phase=='excluded_shape_warmup' else arms)[arm]=dict(answer=answer,generation=value,response_seconds=time.perf_counter()-tick)
        previous=json.loads((CHEAP/'candidates/fit'/a.family/(stem+'.json')).read_text())
        assert arms['global_boundary']['answer']==previous['answer'],('Changed global boundary baseline',a.family,row['id'])
        atomic(dest,dict(id=row['id'],family=a.family,question=row['question'],stratum=row['stratum'],source_group_id=row['source_group_id'],
            arms=arms,order=order,fit_only=True,reference_used_by_generation=False,target_document_id_used_by_generation=False,
            visual_document_ids_are_retrieved_not_gold=True,neural_visual_calls=0,hard_output_cap=512,
            global_boundary_cache_parity=True,warmup_answer_parity={m:warmup[m]['answer']==arms[m]['answer'] for m in order},
            global_retrieved_documents=sorted({c['document_id'] for c in row['original_chunks']}),
            aligned_retrieved_documents=sorted({c['document_id'] for c in row['policy_chunks']}),
            input_sha256={m:hashlib.sha256(json.dumps(specs[m],ensure_ascii=False).encode()).hexdigest() for m in order},
            timing_protocol='All four arms warmed on the same question, then independently shuffled measured order. Same512-token cap; input retrieval variants already prepared. Stage GPU/response intervals, not whole-system or allocated billing.'))
        print(json.dumps(dict(family=a.family,id=row['id'],matched_alignment_pilot_complete=True)),flush=True)

if __name__=='__main__':main()
