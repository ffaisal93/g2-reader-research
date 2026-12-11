"""FIT32 pilot: direct source-conditioned edits, with/without KEEP control."""
import argparse,hashlib,json,os,re,time
from pathlib import Path
from systems.b191_joint_first_value.collect import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b139_shared_prefix_controller.run import BASE_SYSTEM,context,answer
HERE=ROOT/'experiments/b195_direct_source_editor'
SOURCE_SYSTEM=BASE_SYSTEM.replace('a direct visual answer draft, and a grounded evidence note.','an answer draft, the original source pages, and supporting text passages.')
KEEP_SYSTEM=SOURCE_SYSTEM.replace('Return exactly one line beginning with:', 'If no source-supported correction or missing requested fact is established, return KEEP only. Otherwise return exactly one line beginning with:')

def parsed(raw,draft):
    text=raw.strip();pattern=r'^\s*(?:final_answer\s*:\s*)?["\x27*`]*KEEP["\x27*`]*[.!]?(?:\s*$|\s*\n)'
    if re.search(pattern,text,re.I):return draft,True
    return answer(raw),False

def main():
    from systems.b138_state_aware_cascade.runner import Reader
    p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--model',required=True);p.add_argument('--shard-index',type=int,required=True);p.add_argument('--num-shards',type=int,default=4);a=p.parse_args();reader=None
    ids={json.loads(p.read_text())['id'] for p in (ROOT/'experiments/b183_joint_cheap_control/records'/a.family).glob('*.json')};assert len(ids)==32
    rows=[r for r in read(SOURCE/'splits/fit/generation.jsonl') if r['id'] in ids];assert len(rows)==32
    for r in sorted(rows,key=lambda r:r['id'])[a.shard_index::a.num_shards]:
        if time.time()>=float(os.environ.get('SLURM_JOB_END_TIME','inf'))-90:return
        name=hashlib.sha256(r['id'].encode()).hexdigest()+'.json';dest=HERE/'records'/a.family/name;v=json.loads(dest.read_text()) if dest.exists() else dict(id=r['id'],family=a.family,arms={},training_only=True)
        old=json.loads((ROOT/'experiments/b194_joint_reuse_value/states/fit'/a.family/name).read_text());draft=old['joint_answer'];v.update(joint_answer=draft,four_role_answer=old['reference_answer'])
        user='Original question:\n'+r['question']+'\n\nDirect answer draft:\n'+draft+'\n\nRetrieved supporting source text:\n'+context(r['policy_chunks'])
        for arm,system in [('source_editor',SOURCE_SYSTEM),('source_editor_keep',KEEP_SYSTEM)]:
            if arm in v['arms']:continue
            if reader is None:reader=Reader(a.family,a.model);reader.generate('','Reply OK.',cap=1)
            generation=reader.generate(system,user,r['candidate_pages'],cap=512)[0];final,kept=parsed(generation['answer'],draft)
            v['arms'][arm]=dict(answer=final,keep_selected=kept,generation=generation,raw=generation['answer']);atomic(dest,v)
        print(json.dumps(dict(id=r['id'],family=a.family,completed=True)),flush=True)
if __name__=='__main__':main()
