"""Actual unchanged visual prefix collection on new development papers only."""
import argparse, hashlib, json, os, socket, time
from systems.b155_native_early_policy.reserve import ROOT, HERE
from systems.b138_state_aware_cascade.runner import Reader, DIRECT, atomic
from systems.b104_visdom_reader.run_visdom import reader_prompt, GENERIC_QA_PROMPT, extract_sections

def main():
    p=argparse.ArgumentParser();p.add_argument('--family',required=True,choices=['q3','q35','gemma4_e4b'])
    p.add_argument('--model');p.add_argument('--split',required=True,choices=['fit','calibration'])
    p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,required=True)
    p.add_argument('--work-steal',action='store_true')
    a=p.parse_args();folder=HERE/'splits'/a.split
    assert (folder/'INGESTION_READY.json').exists()
    rows=[json.loads(l) for l in (folder/'generation.jsonl').read_text().splitlines()]
    assert all(r['cascade_split']==a.split for r in rows)
    if a.work_steal:
        preferred=rows[a.shard_index::a.num_shards]
        own={r['id'] for r in preferred}
        rows=preferred+[r for r in rows if r['id'] not in own]
    else:rows=rows[a.shard_index::a.num_shards]
    out=HERE/'prefix'/a.split/a.family
    pending=[r for r in rows if not (out/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists()]
    if not pending:return
    deadline=float(os.environ.get('PREFIX_DEADLINE_UNIX','inf'))
    if time.time()>=deadline:return
    reader=Reader(a.family,a.model)
    reader.generate('','Reply OK.',pending[0]['candidate_pages'],1,False)
    for r in pending:
        if time.time()>=deadline:break  # Leave unclaimed rows for queued replicas.
        stem=hashlib.sha256(r['id'].encode()).hexdigest();dest=out/(stem+'.json')
        if dest.exists():continue
        claim=HERE/'prefix_claims'/a.split/a.family/stem
        claim.parent.mkdir(parents=True,exist_ok=True)
        try:claim.mkdir()
        except FileExistsError:continue
        try:
            (claim/'owner.json').write_text(json.dumps(dict(job=os.environ.get('SLURM_JOB_ID'),
                host=socket.gethostname(),pid=os.getpid(),id=r['id']))+'\n')
            if dest.exists():continue
            visual=a.family!='q35'
            system='' if visual else DIRECT
            prompt=reader_prompt(r['question'],GENERIC_QA_PROMPT,'visual') if visual else 'Question: '+r['question']
            value,_,_=reader.generate(system,prompt,r['candidate_pages'],512 if visual else 256,False)
            # An absent final answer is never replaced by an unfinished analysis.
            draft=extract_sections(value['answer'])['Answer'] if visual else value['answer']
            record=dict(id=r['id'], family=a.family, question=r['question'],
                source_group_id=r['source_group_id'], cascade_split=a.split, draft=draft,
                stratum=r['stratum'], dataset=r['dataset'],
                prefix='visual' if visual else 'direct', profile='fusion' if visual else 'full',
                raw_prefix=value['answer'], generation=value, policy_chunks=r['policy_chunks'],
                candidate_pages=r['candidate_pages'], reference_answers_in_generation=False,
                future_full_answer_in_generation=False, features_enabled=False,
                policy_context_uses_target_document_id=False)
            atomic(dest,record)
            print(json.dumps(dict(id=r['id'],family=a.family,split=a.split,
                output_tokens=value['output_tokens'],draft_present=bool(draft.strip()))),flush=True)
        finally:
            (claim/'owner.json').unlink(missing_ok=True);claim.rmdir()

if __name__=='__main__':main()
