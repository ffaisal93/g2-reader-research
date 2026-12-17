"""Validate each model on real GPU calls, then complete the common 64-question panel."""
import fcntl,os,subprocess,time,traceback
from systems.b361_matched_all_method_timing.common import *
from systems.b361_matched_all_method_timing.report import report,audit

def queue():
    out=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%T|%b|%P'],text=True)
    return [line.split('|') for line in out.splitlines() if line]

def smoke_ready(task):
    family=task['family'];paths=[]
    for worker in range(workers(family)):
        rows=assigned(family,task['batch'],worker)
        if not rows:continue
        path=HERE/'full'/family/stem(rows[0])
        if not path.exists():return False
        record=json.loads(path.read_text())
        if not record.get('complete') or set(record['modes'])!=set(METHODS):return False
        paths.append(str(path))
    atomic(HERE/('SMOKE_'+family+'.json'),dict(complete=True,family=family,records=paths,
           all_nine_methods_warmed_and_measured=True,unix=time.time()))
    return True

def main():
    definitions=[json.loads(p.read_text()) for p in (HERE/'tasks').glob('*.json')]
    tasks={t['id']:t for t in definitions}
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            state=json.loads((HERE/'STATE.json').read_text())
            if state.get('phase')=='complete':
                print('Matched timing is already complete and audited.',flush=True);return
            try:
                done={t['id'] for t in definitions if all((HERE/'full'/t['family']/stem(r)).exists() for r in assigned(t['family'],t['batch']))}
                q=queue();active={r[0] for r in q}
                running={i for s in state['submissions'] for i in s['ids'] if s['job']+'_'+str(i) in active}
                smoke_tasks=state['smoke_tasks'];passed={i for i in smoke_tasks if smoke_ready(tasks[i])}
                attempts={i:sum(i in s['ids'] for s in state['submissions']) for i in tasks}
                exhausted=[i for i in tasks if attempts[i]>=6 and i not in done|running]
                if exhausted:raise RuntimeError('Retry limit: '+str(exhausted))
                smoke=[i for i in smoke_tasks if i not in passed|running]
                families={tasks[i]['family'] for i in passed}
                full=[i for i,t in tasks.items() if t['family'] in families and i not in done|running]
                with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submission_lock:
                    fcntl.flock(submission_lock,fcntl.LOCK_EX)
                    slots=max(0,25-sum('gpu' in row[2].lower() for row in queue()))
                    for ids,is_smoke in [(smoke,True),(sorted(full,key=lambda i:(attempts[i],i)),False)]:
                        ids=ids[:slots]
                        if not ids:continue
                        cmd=['sbatch','--parsable','--array='+','.join(map(str,ids)),
                             '--export=ALL,TIMING_SMOKE='+('1' if is_smoke else '0')]
                        if is_smoke:cmd+=['--time=00:50:00','--time-min=00:40:00']
                        else:
                            retried=any(any(i in sub['ids'] and not sub.get('smoke') for sub in state['submissions']) for i in ids)
                            cmd+=['--time-min=01:00:00' if retried else '--time-min=00:30:00']
                        out=subprocess.run(cmd+[str(HERE/'frontier/batch.sbatch')],capture_output=True,text=True)
                        assert out.returncode==0,out.stderr
                        state['submissions'].append(dict(job=out.stdout.strip().split(';')[0],ids=ids,smoke=is_smoke,unix=time.time()))
                        slots-=len(ids)
                state.update(phase='measuring' if len(passed)==len(smoke_tasks) else 'smoke',
                             smoke_models_passed=sorted(families),completed_tasks=len(done),total_tasks=len(tasks),unix=time.time())
                atomic(HERE/'STATE.json',state)
                if time.time()-state.get('last_report',0)>60 or len(done)==len(tasks):
                    completed=report();state['last_report']=time.time();atomic(HERE/'STATE.json',state)
                    if completed:
                        audit()
                        subprocess.run([os.environ.get('TIMING_PYTHON','/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python'),str(ROOT/'papers/draft_refine_acl_20261030/scripts/refresh_matched_timing.py')],check=True)
                        state.update(phase='complete',unix=time.time());atomic(HERE/'STATE.json',state)
                        print('All five models and nine methods completed and audited.',flush=True);return
            except Exception:
                error=traceback.format_exc();print(error,flush=True);state.update(last_error=error,unix=time.time());atomic(HERE/'STATE.json',state)
                if 'Retry limit' in error:raise
            time.sleep(20)

if __name__=='__main__':main()
