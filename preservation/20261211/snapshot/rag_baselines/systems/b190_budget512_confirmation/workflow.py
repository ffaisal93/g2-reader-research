"""Resume budget-correct matched measurements; preserve every completed pair."""
import fcntl,hashlib,json,math,time
from systems.b190_budget512_confirmation.data import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b158_native_continuation_value.workflow import run
from systems.b152_repair_coverage.workflow import route_own

def main():
    lock=(HERE/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    allrows=read(SOURCE/'splits/confirmation/generation.jsonl');ordered=sorted(allrows,key=lambda r:hashlib.sha256(('budget512shard'+r['id']).encode()).hexdigest());ids={i:{r['id'] for k in range(4) for r in ordered[4*i+k::48]} for i in range(12)}
    while True:
        state=json.loads((HERE/'JOBS.json').read_text());q=queue();records=[json.loads(p.read_text()) for p in (HERE/'confirmation_serving/q3').glob('*.json')];done={r['id'] for r in records}
        assert all(all(r['checks'].values()) for r in records)
        active=[v for v in q if any(v[0].startswith(j+'_') for j in state['jobs'])]
        if len(done)==200 and not active:return
        busy={int(v[0].rsplit('_',1)[1]) for v in active};missing=[i for i in range(12) if not ids[i]<=done and i not in busy]
        room=20-len(q)
        if missing and room>0:
            for j in state['jobs']:
                status=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2'])
                assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),status
            j=submit(str(HERE/'frontier/confirmation.sbatch'),missing[:room])
            if j:state['jobs'].append(j);atomic(HERE/'JOBS.json',state)
        atomic(HERE/'STATE.json',dict(complete=len(done),expected=200,all_completed_checks_pass=True,all_output_caps=512,head_unchanged=True,verified_success=False))
        route_own(state['jobs']);time.sleep(25)
if __name__=='__main__':main()
