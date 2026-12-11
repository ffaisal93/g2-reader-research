"""Replay fixed non-oracle lookup proposals against cached CAL target tokens.

This measures opportunities and extra token work, NOT hardware speed or a
quality-preserving implementation. In particular Q35's recurrent cache cannot
be naively cropped: rejected blocks require state restoration/replay.
"""
import json,time,os
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');SOURCE=ROOT/'experiments/b156_native_source_clean_policy';BANK=ROOT/'experiments/b194_joint_reuse_value';HERE=ROOT/'experiments/b208_source_copy_decode'
ROLES=['joint','search','locate','ground','solve']
ANCHORS=tuple(map(int,os.environ.get('LOOKUP_ANCHORS','4,3').split(',')))
ACTIVE=tuple(os.environ.get('LOOKUP_ROLES',','.join(ROLES)).split(','))
def read(p):
    with p.open() as f:return [json.loads(s) for s in f if s.strip()]

def index(texts,width):
    candidates=defaultdict(Counter)
    for tokens in texts:
        for size in ANCHORS:
            for i in range(size,len(tokens)):
                tail=tuple(tokens[i:i+width])
                if tail:candidates[tuple(tokens[i-size:i])][tail]+=1
    # First occurrence breaks frequency ties. Actual future target tokens never
    # select among competing proposals.
    return {key:counts.most_common(1)[0][0] for key,counts in candidates.items()}

def replay(target,runtime,static,width,hybrid):
    n=len(target);pos=min(1,n);calls=0;work=0;copied=0;proposals=0;rejected=0;replays=0
    while pos<n:
        proposal=()
        for size in ANCHORS:
            if pos<size:continue
            key=tuple(target[pos-size:pos])
            if key in runtime:proposal=runtime[key];break
            if key in static:proposal=static[key];break
        proposal=proposal[:min(width,n-pos)]
        calls+=1
        if not proposal:work+=1;pos+=1;continue
        proposals+=1;work+=len(proposal)+1;r=0
        for a,b in zip(proposal,target[pos:]):
            if a!=b:break
            r+=1
        copied+=r
        if r<len(proposal):
            rejected+=1
            if hybrid:
                # Conservative implementation: restore the pre-proposal cache
                # and reprocess the certified prefix to rebuild recurrent state.
                calls+=1;work+=r+1;replays+=1
        pos+=min(r+1,n-pos)
    return dict(tokens=n,normal_decode_calls=max(0,n-1),target_calls=calls,target_token_work=work,copied_tokens=copied,proposal_blocks=proposals,rejected_blocks=rejected,recurrent_replays=replays)

def outputs(r):return dict(joint=r['joint_answer'],**{role:r['continuation_trace'][i]['answer'] for i,role in enumerate(ROLES[1:])})

def main():
    models={'q3':'Qwen-Qwen3-VL-2B-Instruct','q35':'Qwen-Qwen3.5-2B'};result={}
    for family,model in models.items():
        tok=AutoTokenizer.from_pretrained(ROOT.parent/'models'/model,local_files_only=True)
        encode=lambda text:tok.encode(text,add_special_tokens=False)
        fit=[json.loads(p.read_text()) for p in sorted((BANK/'states/fit'/family).glob('*.json'))]
        static_texts={role:[encode(outputs(r)[role]) for r in fit] for role in ACTIVE}
        source={r['id']:r for r in read(SOURCE/'splits/calibration/generation.jsonl')};manifest={r['document']:r for r in read(SOURCE/'splits/calibration/pdf_manifest.jsonl')};pages={};collected=[]
        for p in sorted((BANK/'states/calibration'/family).glob('*.json')):
            record=json.loads(p.read_text());row=source[record['id']];ocr=[]
            for page in row['candidate_pages']:
                d=page['document_id']
                if d not in pages:pages[d]=json.loads((SOURCE/'extraction'/d/(manifest[d]['pdf_sha256']+'.json')).read_text())['pages']
                ocr.append(pages[d][page['page_index']])
            texts=outputs(record);q=row['question'];runtime={
                'joint':[q,*[c['text'] for c in row['policy_chunks']],*ocr],
                'search':[q],
                'locate':[q,texts['search'],*ocr],
                'ground':[q,*[text for page,text in zip(row['candidate_pages'],ocr) if page['id'] in record['selected_pages']]],
                'solve':[q,texts['joint'],texts['ground']]}
            collected.append((texts,{role:[encode(t) for t in runtime[role]] for role in ROLES}))
        summaries={}
        for width in [8,16]:
            static={role:index(static_texts[role],width) for role in ACTIVE};runs={role:[] for role in ACTIVE}
            for texts,runtime in collected:
                for role in ACTIVE:runs[role].append(replay(encode(texts[role]),index(runtime[role],width),static[role],width,family=='q35'))
            summaries[str(width)]={}
            for role,items in runs.items():
                sums={k:int(sum(v[k] for v in items)) for k in items[0]};base=max(1,sums['normal_decode_calls'])
                summaries[str(width)][role]=dict(**sums,target_forward_call_reduction_percent=100*(1-sums['target_calls']/base),target_token_work_per_normal_decode_call=sums['target_token_work']/base,copied_fraction=sums['copied_tokens']/max(1,sums['tokens']))
            print(json.dumps(dict(family=family,width=width,roles=summaries[str(width)])),flush=True)
        result[family]=summaries
    label='' if ANCHORS==(4,3) and ACTIVE==tuple(ROLES) else '_'+('_'.join(map(str,ANCHORS)))+'_'+'_'.join(ACTIVE)
    (HERE/('REPLAY_RESULTS'+label+'.json')).write_text(json.dumps(dict(models=result,anchors=ANCHORS,roles=ACTIVE,calibration_only=True,static_banks_from_FIT_only=True,proposal_choice_never_uses_future_target_tokens=True,
        future_tokens_used_only_for_offline_acceptance_replay=True,no_new_model_calls=True,no_hardware_speedup_claim=True,no_actual_quality_parity_test_yet=True,
        hybrid_replay_cost_counted_as_extra_target_pass=True,reconstructed_from_decoded_strings=True,eos_and_special_token_boundary_effects_not_modeled=True),indent=2)+'\n')

if __name__=='__main__':main()
