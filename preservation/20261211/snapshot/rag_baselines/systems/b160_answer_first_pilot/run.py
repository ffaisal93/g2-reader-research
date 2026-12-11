"""Training-only fixed-budget format pilot; never changes B159 cached roots."""
import argparse,hashlib,json
from pathlib import Path
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.collect import ROOT,SOURCE
from systems.b139_shared_prefix_controller.run import context,reader_prompt,GENERIC_QA_PROMPT,extract_sections
HERE=ROOT/'experiments/b160_answer_first_pilot'

def reserve():
    rows=read(SOURCE/'splits/fit/generation.jsonl');chosen=[]
    for stratum in sorted({r['stratum'] for r in rows}):
        local=sorted([r for r in rows if r['stratum']==stratum],key=lambda r:hashlib.sha256(('answer-first-v1'+r['id']).encode()).hexdigest())
        chosen+=local[:16]
    assert len(chosen)==32 and all(r['cascade_split']=='fit' for r in chosen)
    return sorted(chosen,key=lambda r:r['id'])

def answer_first(prompt):
    old='## Evidence:\n\n            ## Chain of Thought:\n\n            ## Answer:'
    new='## Answer:\n\n            ## Evidence:\n\n            ## Chain of Thought:'
    assert prompt.count(old)==1
    return prompt.replace(old,new)

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);a=p.parse_args()
    from systems.b138_state_aware_cascade.runner import Reader
    rows=reserve()[a.shard_index::8];reader=None
    for row in rows:
        stem=hashlib.sha256(row['id'].encode()).hexdigest();dest=HERE/'records'/a.family/(stem+'.json')
        if dest.exists():continue
        if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
        baseline_prompt=reader_prompt(row['question'],GENERIC_QA_PROMPT,'text',context(row['original_chunks']))
        if a.family!='q35':
            baseline=json.loads((SOURCE/'prefix_text/fit'/a.family/(stem+'.json')).read_text())['generation']
            assert baseline['max_tokens']==512
        else:baseline=reader.generate('',baseline_prompt,cap=512)[0]
        revised=answer_first(baseline_prompt);generated=reader.generate('',revised,cap=512)[0]
        assert baseline['input_tokens']==generated['input_tokens'],(baseline['input_tokens'],generated['input_tokens'])
        atomic(dest,dict(id=row['id'],family=a.family,stratum=row['stratum'],split='fit',
            source_group_id=row['source_group_id'],question=row['question'],
            baseline=dict(generation=baseline,answer=extract_sections(baseline['answer'])['Answer']),
            answer_first=dict(generation=generated,answer=extract_sections(generated['answer'])['Answer']),
            changed_only_section_order=True,same_chunks_and_cap=True,references_used_by_generation=False,
            baseline_cached=a.family!='q35',absolute_gpu_timing_comparison_not_claimed=True))
        print(json.dumps(dict(family=a.family,id=row['id'],complete=True)),flush=True)

if __name__=='__main__':main()
