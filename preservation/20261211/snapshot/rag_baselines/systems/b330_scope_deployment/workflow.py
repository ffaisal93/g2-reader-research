"""Bounded, resumable acquisition; alignment and quality gates precede expansion."""
import argparse
import fcntl
import json
import subprocess
import time
from systems.b330_scope_deployment.audit import HERE,ROOT,FAMILIES,read,atomic
from systems.b330_scope_deployment.collect import closed,stem


def queue():
    return [line.split('|') for line in subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%P|%q|%T'],text=True).splitlines() if line.strip()]


def submit(script,indices):
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        room=20-len(queue());indices=indices[:max(0,room)]
        if not indices:return None,[]
        value=subprocess.check_output(['sbatch','--parsable','--array='+','.join(map(str,indices)),str(HERE/'frontier'/script)],text=True).strip().split(';')[0]
        return value,indices


def promote_pending(state):
    """Use the single develop slot without exceeding the total expanded limit."""
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);items=queue()
        if any(partition=='service' or qos=='develop' for uid,partition,qos,status in items):return
        own={s['job'] for key in ['balanced_submissions','grade_submissions','full_submissions','full_grade_submissions','concurrency_submissions','concurrency_grade_submissions'] for s in state.get(key,[])}
        pending=[uid for uid,partition,qos,status in items if status=='PENDING' and uid.split('_')[0] in own]
        if pending:
            result=subprocess.run(['scontrol','update','JobId='+pending[0],'Partition=service','QOS=develop'],capture_output=True,text=True)
            if result.returncode==0:print(json.dumps(dict(develop_job=pending[0])),flush=True)


def advance_full(state,active):
    from systems.b330_scope_deployment.full import prepare,report
    if not (HERE/'full/PROTOCOL.json').exists():prepare()
    rows=read(HERE/'FULL_INPUTS.jsonl');state.setdefault('full_submissions',[])
    files={fam:{p.name for p in (HERE/'full/records'/fam).glob('*.json')} for fam in FAMILIES}
    complete={i:all(stem(row) in files[FAMILIES[i%3]] for worker in range(4) for row in rows[4*(i//3)+worker::192]) for i in range(144)}
    running={i for s in state['full_submissions'] for i in s['indices'] if s['job']+'_'+str(i) in active}
    attempts={i:sum(i in s['indices'] for s in state['full_submissions']) for i in range(144)}
    failed=[i for i in range(144) if attempts[i]>=2 and not complete[i] and i not in running]
    state['full_complete_questions']={fam:len(v) for fam,v in files.items()}
    state['full_complete_tasks']=sum(complete.values())
    if failed:
        state.update(phase='requires_full_failure_review',full_failed_tasks=failed);report();return True
    pending=[i for i in range(144) if not complete[i] and i not in running]
    pending.sort(key=lambda i:(attempts[i],i))
    job,indices=submit('full.sbatch',pending)
    if job:state['full_submissions'].append(dict(job=job,indices=indices,unix=time.time()))
    state['phase']='full_acquisition'
    if all(complete.values()):
        from systems.b330_scope_deployment.grade import prepare as prepare_grade
        if not (HERE/'full/teacher/PREPARATION.json').exists():prepare_grade(True)
        state.setdefault('full_grade_submissions',[])
        done={i for i in range(16) if (HERE/'full/teacher'/('COMPLETE_'+str(i)+'.json')).exists()}
        attempted={i for s in state['full_grade_submissions'] for i in s['indices']}
        running={i for s in state['full_grade_submissions'] for i in s['indices'] if s['job']+'_'+str(i) in active}
        job,indices=submit('full_grade.sbatch',[i for i in range(16) if i not in attempted and i not in done])
        if job:state['full_grade_submissions'].append(dict(job=job,indices=indices))
        state['phase']='full_offline_quality_audit'
        if attempted-running-done:state['phase']='requires_full_grade_failure_review';report();return True
        if len(done)==16:state['phase']='full_complete';report();return True
    report();return False


def advance_concurrency(state,active):
    from systems.b330_scope_deployment.concurrency import report
    state.setdefault('concurrency_submissions',[])
    done={i for i,fam in enumerate(FAMILIES) if all((HERE/'concurrency'/fam/('replicate'+str(worker))/(str(c)+'_'+mode+'.json')).exists() for worker in range(4) for c in [1,4,8] for mode in ['compiled','fusion'])}
    attempted={i for s in state['concurrency_submissions'] for i in s['indices']}
    running={i for s in state['concurrency_submissions'] for i in s['indices'] if s['job']+'_'+str(i) in active}
    failed=attempted-running-done
    if failed:
        state['concurrency_failure_review']=sorted(failed);report();return False
    job,indices=submit('concurrency.sbatch',[i for i in range(3) if i not in attempted])
    if job:state['concurrency_submissions'].append(dict(job=job,indices=indices))
    if len(done)==3:
        from systems.b330_scope_deployment.grade import prepare_concurrency
        if not (HERE/'concurrency/teacher/PREPARATION.json').exists():prepare_concurrency()
        state.setdefault('concurrency_grade_submissions',[])
        graded={i for i in range(4) if (HERE/'concurrency/teacher'/('COMPLETE_'+str(i)+'.json')).exists()}
        previous={i for s in state['concurrency_grade_submissions'] for i in s['indices']}
        active_grades={i for s in state['concurrency_grade_submissions'] for i in s['indices'] if s['job']+'_'+str(i) in active}
        job,indices=submit('concurrency_grade.sbatch',[i for i in range(4) if i not in previous and i not in graded])
        if job:state['concurrency_grade_submissions'].append(dict(job=job,indices=indices))
        if previous-active_grades-graded:state['concurrency_grade_failure_review']=sorted(previous-active_grades-graded)
        if len(graded)==4:state['concurrency_complete']=True;report();return True
    report();return False


def step():
    with (HERE/'WORKFLOW.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        state=json.loads((HERE/'STATE.json').read_text());state['unix']=time.time()
        if not (HERE/'FROZEN_SERVING.json').exists():
            paths=[HERE/'alignment'/('worker'+str(i)+'.json') for i in [0,1,3]]
            if all(p.exists() and json.loads(p.read_text())['accepted'] for p in paths):
                from systems.b330_scope_deployment.collect import freeze
                freeze();state['phase']='balanced_acquisition'
            else:
                state['phase']='alignment'
                if state.get('job') and not any(v[0]==state['job'] for v in queue()):
                    status=subprocess.check_output(['sacct','-X','-n','-j',state['job'],'--format=State','-P'],text=True).strip()
                    if any(v in status for v in ['FAILED','CANCELLED','TIMEOUT','COMPLETED','OUT_OF_MEMORY']):
                        state.update(phase='alignment_requires_review',alignment_terminal_state=status)
                        atomic(HERE/'STATE.json',state);return True
                atomic(HERE/'STATE.json',state);return False
        q=queue();active={v[0] for v in q}
        state.setdefault('balanced_submissions',[])
        rows=read(HERE/'BALANCED_INPUTS.jsonl')
        complete={i:all(closed(FAMILIES[i%3],r) for r in rows[4*(i//3):4*(i//3)+4]) for i in range(75)}
        running={i for s in state['balanced_submissions'] for i in s['indices'] if s['job']+'_'+str(i) in active}
        attempted={i for s in state['balanced_submissions'] for i in s['indices']}
        # Do not endlessly spend allocations on a recurring implementation failure.
        failed=sorted(attempted-running-{i for i,v in complete.items() if v})
        state['unfinished_previous_tasks']=failed
        if failed:
            state['phase']='requires_failure_review'
        else:
            pending=[i for i in range(75) if not complete[i] and i not in running]
            job,indices=submit('balanced.sbatch',pending)
            if job:
                state['balanced_submissions'].append(dict(job=job,indices=indices,unix=time.time()))
                print(json.dumps(dict(balanced_job=job,indices=indices)),flush=True)
            state['phase']='balanced_acquisition'
        state['balanced_complete_tasks']=sum(complete.values())
        state['balanced_complete_pairs']={fam:sum(closed(fam,r) for r in rows) for fam in FAMILIES}
        if all(complete.values()):
            from systems.b330_scope_deployment.grade import prepare
            if not (HERE/'balanced/teacher/PREPARATION.json').exists():prepare()
            state.setdefault('grade_submissions',[])
            grade_active={i for s in state['grade_submissions'] for i in s['indices'] if s['job']+'_'+str(i) in active}
            grade_attempted={i for s in state['grade_submissions'] for i in s['indices']}
            done={i for i in range(4) if (HERE/'balanced/teacher'/('COMPLETE_'+str(i)+'.json')).exists()}
            pending=[i for i in range(4) if i not in grade_attempted and i not in done]
            job,indices=submit('grade.sbatch',pending)
            if job:state['grade_submissions'].append(dict(job=job,indices=indices))
            state['phase']='offline_quality_audit'
            if grade_attempted-grade_active-done:state['phase']='requires_grade_failure_review'
            from systems.b330_scope_deployment.report import main
            passed=main()
            if len(done)==4:
                state['phase']='balanced_passed_ready_for_full' if passed else 'balanced_failed_requires_diagnosis'
                if passed:
                    concurrent_done=advance_concurrency(state,active)
                    full_done=advance_full(state,active)
                    finished=full_done and concurrent_done
                    if full_done and not concurrent_done:state['phase']='full_finished_concurrency_pending'
                else:finished=True
                promote_pending(state);atomic(HERE/'STATE.json',state);return finished
        promote_pending(state)
        atomic(HERE/'STATE.json',state)
        return state['phase']=='requires_failure_review'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args()
    while not step():
        if a.once:break
        time.sleep(20)
