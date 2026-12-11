"""Strong shared-instruction fusion control on the SAME internal sources.

This is an aligned-input VisDoM-style control, not a full benchmark rerun.
No labels, references or target-document metadata enter reader calls.
"""
import argparse,hashlib,json,os,time
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
from systems.b292_trained_source_critic.data import HERE as CRITIC
from systems.b139_shared_prefix_controller.run import context
from systems.b104_visdom_reader.run_visdom import reader_prompt,GENERIC_QA_PROMPT,extract_sections,combine_prompt,final_answer
HERE=ROOT/'experiments/b294_matched_fusion_control'

def prepare():
    rows=[r for r in read(CRITIC/'data/q3.jsonl') if r['split']=='validation']
    write(HERE/'INPUTS.jsonl',[{k:r[k] for k in ['id','question','candidate_pages','policy_chunks','curriculum','stratum']} for r in rows])
    atomic(HERE/'PROTOCOL.json',dict(n=128,models=['q3','q35','gemma4_e4b'],purpose='Do not mistake beating the fixed planning reference for beating the matched fusion control.',no_weight_updates=True,internal_training_validation_only=True,not_fresh=True,visual_inputs='Same actual top-five native pages or one known ChartQA image; same source bitmap and pixel cap as J/R.',text_inputs='Same scoped policy_chunks as J/T; aligned-input VisDoM-style control. Historical global-BM25 fusion is not silently aliased to this control.',instruction='Existing GENERIC_QA_PROMPT and released reader/fusion templates, no dataset-specific instruction.',caps=dict(visual=512,text=512,fusion=512),fusion_cap='512 consistent with the user-approved text/solver budget; legacy1000 outputs archived before any grading.',thinking=False,raw_sections_retained=True,parser='Existing tolerant explicit headings; never substitute unfinished analysis for a missing final answer.',serving='Collection only, not parallel latency or conditional cost evidence.'))

def collect(a):
    from systems.b138_state_aware_cascade.runner import Reader
    reader=None
    for row in read(HERE/'INPUTS.jsonl')[a.shard_index::a.num_shards]:
        stem=hashlib.sha256(row['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/stem
        v=json.loads(dest.read_text()) if dest.exists() else dict(id=row['id'],family=a.family,stages={},complete=False)
        if v['complete']:continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
        def call(k,user,pages=None,cap=512):
            nonlocal reader
            if k not in v['stages']:
                if reader is None:reader=Reader(a.family,a.model)
                v['stages'][k]=reader.generate('',user,pages,cap=cap)[0];atomic(dest,v)
            return v['stages'][k]['answer']
        old=ROOT/'experiments/b156_native_source_clean_policy/prefix/fit'/a.family/stem
        if 'visual' not in v['stages'] and row['curriculum']=='native_fit' and a.family in ['q3','gemma4_e4b'] and old.exists():
            cached=json.loads(old.read_text());assert cached['question']==row['question'] and cached['candidate_pages']==row['candidate_pages'] and cached['generation']['max_tokens']==512 and cached['prefix']=='visual'
            v['stages']['visual']=cached['generation'];v['exact_native_visual_control_reused']=True;atomic(dest,v)
        visual=call('visual',reader_prompt(row['question'],GENERIC_QA_PROMPT,'visual'),row['candidate_pages'])
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
        text=call('text',reader_prompt(row['question'],GENERIC_QA_PROMPT,'text',context(row['policy_chunks'])))
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-65:return
        fused=call('fusion',combine_prompt(row['question'],extract_sections(visual),extract_sections(text)),cap=512)
        v.update(answer=final_answer(fused).strip(),complete=True,no_reference_seen=True,no_target_id_seen=True,matched_source_budget=True,missing_final_section=not bool(final_answer(fused).strip()),reader_truncations={k:s['output_tokens']>=s['max_tokens'] for k,s in v['stages'].items()});atomic(dest,v)
        print(json.dumps(dict(id=row['id'],family=a.family,complete=True)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','collect']);p.add_argument('--family');p.add_argument('--model');p.add_argument('--shard-index',type=int,default=0);p.add_argument('--num-shards',type=int,default=8);a=p.parse_args();prepare() if a.phase=='prepare' else collect(a)
