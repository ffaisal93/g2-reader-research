"""Remove measured pair-order bias using independent source-quality checks.

Offline diagnostic replays source prefill only, because candidate answers are
already observed. This is a collection speed optimization, not an online saving.
An unchanged B276 A/B query must match the saved original logits exactly first.
"""
import argparse, functools, hashlib, json, os, time
import torch
from systems.b276_unanchored_cached_choice.run import capture,score as ab_score,DATA,FAMILIES,HERE as CONTROL
from systems.b277_cached_source_fusion.run import prepared
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
HERE=ROOT/'experiments/b278_pointwise_source_choice'
PROMPT='Check the proposed answer against the original retrieved document sources supplied earlier. Is the answer correct, is every asserted fact supported with the matching entity, value, unit and condition, and does it answer every requested part? Saying that requested information is unavailable does not supply that information. Ignore harmless wording and formatting differences. Return Yes only if all these checks hold, otherwise No. Return only Yes or No.\nQuestion: {question}\nProposed answer:\n{answer}'

def prefix_only(reader,system,user,pages):
    old=reader.generate
    @functools.wraps(old)
    def short(*args,**kwargs):kwargs['cap']=1;return old(*args,**kwargs)
    reader.generate=short
    try:value,history,prefix=capture(reader,system,user,pages)
    finally:reader.generate=old
    del history
    return value,prefix

def score(reader,state,question,answer):
    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);tick=time.perf_counter();start.record();x,_=prepared(reader,state,PROMPT.format(question=question,answer=answer));ids=[reader.processor.tokenizer.encode(t,add_special_tokens=False) for t in ['No','Yes']];assert all(len(v)==1 for v in ids);ids=[v[0] for v in ids]
    with torch.inference_mode():out=reader.model(**x,return_dict=True)
    logits=out.logits[0,-1].float();pair=logits[ids];prob=float(torch.softmax(pair,-1)[1]);top=int(logits.argmax());end.record();torch.cuda.synchronize()
    return dict(probability_yes=prob,no_yes_logits=pair.cpu().tolist(),top_token=reader.processor.tokenizer.decode([top]),top_token_is_yes_no=top in ids,query_gpu_seconds=start.elapsed_time(end)/1000,query_wall_seconds=time.perf_counter()-tick,cache_copy_and_preparation_included=True,no_image_reencoding=True,new_query_tokens=int(x['input_ids'].shape[-1]))

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import BASE
    from systems.b139_shared_prefix_controller.run import context
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);args=p.parse_args();reader=Reader(args.family,args.model)
    for r in read(DATA/'INPUTS.jsonl')[args.shard_index::args.num_shards]:
        name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/args.family/name
        if dest.exists():continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-30:return
        old=json.loads((CONTROL/'records'/args.family/name).read_text());j=old['candidates']['joint'];t=old['candidates']['text']
        prefill,prefix=prefix_only(reader,BASE,'Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks']),r['candidate_pages'])
        control=ab_score(reader,prefix,r['question'],j,t);expected=old['decisions']['source_only']['joint_first']['ab_logits'];assert control['ab_logits']==expected,('Prefill-only source replay changed query logits',args.family,r['id'],control['ab_logits'],expected)
        scores={'joint':score(reader,prefix,r['question'],j)};scores['text']=score(reader,prefix,r['question'],t) if t!=j else scores['joint']
        margin=(scores['text']['no_yes_logits'][1]-scores['text']['no_yes_logits'][0])-(scores['joint']['no_yes_logits'][1]-scores['joint']['no_yes_logits'][0]);atomic(dest,dict(id=r['id'],family=args.family,scores=scores,choose_text=margin>0,relative_support_margin=margin,equal_candidate_skipped=t==j,source_prefill_replay_exact_AB_logits=True,diagnostic_control=control,prefill_generation=prefill,fit_only=True,no_weight_updates=True,no_teacher_online=True,no_warm_serving_claim=True,original_candidates_not_regenerated=True));del prefix
        print(json.dumps(dict(id=r['id'],family=args.family,complete=True)),flush=True)

if __name__=='__main__':main()
