"""Resume the bounded FIT pilot and grade only complete paired records."""
import fcntl,json,time
from systems.b181_answer_evidence_boundary.run import HERE
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b158_native_continuation_value.workflow import run
from systems.b152_repair_coverage.workflow import route_own


def main():
    lock=(HERE/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    families=['q3','gemma4_e4b']
    while True:
        s=json.loads((HERE/'JOBS.json').read_text());q=queue();s['generation']=[j for j in s['generation'] if j]
        counts={f:len(list((HERE/'records'/f).glob('*.json'))) for f in families}
        active=any(any(v[0].startswith(j+'_') for j in s['generation']) for v in q)
        atomic(HERE/'STATE.json',dict(phase='FIT_paired_solver_pilot',records=counts,expected_each=32,confirmation_used=False,success=False))
        if all(n==32 for n in counts.values()) and not active:
            from systems.b181_answer_evidence_boundary.grade import prepare,report
            if not (HERE/'teacher/PREPARATION.json').exists():prepare()
            required=read(HERE/'teacher/primary_inputs.jsonl')
            complete=all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in required)
            grading=s.get('grading');running=grading and any(v[0].startswith(grading+'_') or v[0]==grading for v in q)
            if complete and not running:report();return
            if not running:
                if grading:
                    states=run(['sacct','-n','-X','-j',grading,'--format=State','--parsable2'])
                    assert not any(v in states for v in ['FAILED','OUT_OF_MEMORY']),states
                j=submit(str(HERE/'frontier/grade.sbatch'),[0])
                if j:s['grading']=j;atomic(HERE/'JOBS.json',s)
            # Do not take a develop/extended slot ahead of ongoing tiny-policy
            # training; batch jobs can still run on all available normal nodes.
        elif not active:
            for j in s['generation']:
                states=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2'])
                assert not any(v in states for v in ['FAILED','OUT_OF_MEMORY']),states
            j=submit(str(HERE/'frontier/run.sbatch'),[i for i in [0,2,3,5] if counts['q3' if i%3==0 else 'gemma4_e4b']<32])
            if j:s['generation'].append(j);atomic(HERE/'JOBS.json',s)
        time.sleep(25)


if __name__=='__main__':main()
