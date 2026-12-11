"""Publish closed controls to the existing offline graders' stable shards."""
import fcntl,hashlib,json,os
from systems.b288_full_reference_controls.run import HERE,ACTORS
from systems.b156_native_source_clean_policy.native import read,write,atomic
from systems.b138_state_aware_cascade.canonical import key

def main():
    with (HERE/'FINALIZATION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);gold={r['question_id']:r for r in read(HERE/'DIAGNOSTIC.jsonl')};requests={};mapping={};counts={}
        for family in ['q3','q35','gemma4_e4b']:
            values=[json.loads(p.read_text()) for p in (HERE/'records'/family).glob('*.json')];values=[v for v in values if v.get('complete')];counts[family]=len(values)
            for v in values:
                r=gold[v['id']];uid=key(v['id'],v['answer']);requests[uid]=dict(uid=uid,id=v['id'],question=r['question'],draft=v['answer'],reference=r['reference_answer']);mapping[family+'::'+v['id']]=uid
        write(HERE/'PRIMARY_EXTRA.jsonl',sorted(requests.values(),key=lambda r:r['uid']));atomic(HERE/'MAP.json',mapping);atomic(HERE/'STATUS.json',dict(complete=counts,all_controls_ready=all(v==128 for v in counts.values()),judged=sum((ACTORS/'teacher/primary'/(uid+'.json')).exists() for uid in requests),unique_requests=len(requests),offline_judge_only=True))

if __name__=='__main__':main()
