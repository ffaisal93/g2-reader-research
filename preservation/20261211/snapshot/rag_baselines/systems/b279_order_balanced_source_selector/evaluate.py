"""Read-only observed-choice checks; source prefill always uses frozen base."""
import argparse,hashlib,json,os,time
from peft import PeftModel
from systems.b279_order_balanced_source_selector.data import HERE
from systems.b278_pointwise_source_choice.run import prefix_only
from systems.b276_unanchored_cached_choice.run import score,HERE as CONTROL
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    from systems.b183_joint_cheap_control.run import BASE
    from systems.b139_shared_prefix_controller.run import context
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=8);args=p.parse_args();reader=Reader(args.family,args.model);model=PeftModel.from_pretrained(reader.model,str(HERE/'training'/args.family/'adapter'),is_trainable=False).eval()
    for r in read(HERE/'data'/(args.family+'.jsonl'))[args.shard_index::args.num_shards]:
        name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=HERE/'evaluation'/args.family/name
        if dest.exists():continue
        if time.time()>float(os.environ.get('SLURM_JOB_END_TIME','inf'))-35:return
        with model.disable_adapter():_,prefix=prefix_only(reader,BASE,'Question: '+r['question']+'\n\nRetrieved supporting text chunks:\n'+context(r['policy_chunks']),r['candidate_pages'])
        if r['native']:
            with model.disable_adapter():control=score(reader,prefix,r['question'],r['answers']['joint'],r['answers']['text'])
            old=json.loads((CONTROL/'records'/args.family/name).read_text());assert control['ab_logits']==old['decisions']['source_only']['joint_first']['ab_logits'],'Disabled base source control changed'
        else:control=None
        values={}
        for order,first,second in [('joint_first','joint','text'),('text_first','text','joint')]:values[order]=score(reader,prefix,r['question'],r['answers'][first],r['answers'][second])
        f=values['joint_first']['ab_logits'];rev=values['text_first']['ab_logits'];margin=(f[1]-f[0])-(rev[1]-rev[0]);atomic(dest,dict(id=r['id'],family=args.family,split=r['split'],native=r['native'],scores=values,relative_text_margin=margin,choose_text=margin>0,disabled_source_control=control,no_new_answer_generation=True,no_weights_updated=True,no_warm_serving_claim=True));del prefix
        print(json.dumps(dict(id=r['id'],family=args.family,complete=True)),flush=True)

if __name__=='__main__':main()
