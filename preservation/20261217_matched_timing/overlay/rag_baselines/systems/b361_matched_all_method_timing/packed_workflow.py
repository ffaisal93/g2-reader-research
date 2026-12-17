"""Smoke all models, finish remaining shards and publish audited matched times."""
import fcntl,os,subprocess,time,traceback
from systems.b361_matched_all_method_timing.common import *
from systems.b361_matched_all_method_timing.report import report,audit
from systems.b361_matched_all_method_timing.workflow import smoke_ready

def queue():
    out=subprocess.check_output(['squeue','-h','-r','-u','faisalf','-o','%i|%T|%b|%D|%q'],text=True)
    return [r.split('|') for r in out.splitlines() if r]

def main():
    tasks={json.loads(p.read_text())['id']:json.loads(p.read_text()) for p in (HERE/'tasks').glob('*.json')}
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            state=json.loads((HERE/'STATE.json').read_text())
            if state.get('phase')=='complete':return
            try:
                done={i for i,t in tasks.items() if all((HERE/'full'/t['family']/stem(r)).exists() for r in assigned(t['family'],t['batch']))}
                passed={i for i in state['smoke_tasks'] if smoke_ready(tasks[i])}
                complete=report()
                if complete:
                    audit()
                    before=json.loads((HERE/'QUALITY_BEFORE_TIMING.json').read_text());ledger_path=ROOT/'papers/draft_refine_acl_20261030/data/main_comparison_verified.json'
                    subprocess.run(['/lustre/orion/lrn088/scratch/faisalf/multilingual_uncertainty/.venv/bin/python',str(ROOT/'papers/draft_refine_acl_20261030/scripts/refresh_matched_timing.py')],check=True)
                    after=json.loads(ledger_path.read_text())['models']
                    assert all(c[k]==after[f][m][k] for f,mm in before.items() for m,c in mm.items() for k in c)
                    atomic(HERE/'QUALITY_PRESERVATION_AUDIT.json',dict(complete=True,all_45_original_quality_cells_unchanged=True))
                    state.update(phase='complete',completed_tasks=len(tasks),unix=time.time());atomic(HERE/'STATE.json',state);return
                q=queue();active={r[0] for r in q};live=[s for s in state['submissions'] if s['job'] in active]
                smoke=len(passed)<len(state['smoke_tasks'])
                candidates=[i for i in state['smoke_tasks'] if i not in passed] if smoke else sorted(set(tasks)-done)
                attempts={i:sum(i in s['ids'] for s in state['submissions']) for i in candidates}
                if not live and any(n>=3 for n in attempts.values()):raise RuntimeError('Retry limit: '+str(attempts))
                if not live and candidates:
                    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submit_lock:
                        fcntl.flock(submit_lock,fcntl.LOCK_EX);q=queue()
                        available=max(0,25-sum(int(r[3]) for r in q if 'gpu' in r[2].lower()))
                        if available and not any(r[4]=='debug' for r in q):
                            ids=candidates[:available]
                            cmd=['sbatch','--parsable','--nodes='+str(len(ids)),
                                 '--export=ALL,TIMING_SMOKE='+str(int(smoke))+',TIMING_TASK_IDS='+','.join(map(str,ids))]
                            # Export the comma-separated IDs through the environment; --export treats commas as separators.
                            env=os.environ.copy();env.update(TIMING_TASK_IDS=','.join(map(str,ids)),TIMING_SMOKE=str(int(smoke)))
                            cmd=['sbatch','--parsable','--nodes='+str(len(ids)),'--export=ALL']
                            if smoke:cmd+=['--time=00:50:00','--time-min=00:40:00']
                            out=subprocess.run(cmd+[str(HERE/'frontier/packed.sbatch')],env=env,capture_output=True,text=True);assert out.returncode==0,out.stderr
                            state['submissions'].append(dict(job=out.stdout.strip().split(';')[0],ids=ids,smoke=smoke,nodes=len(ids),unix=time.time()))
                state.update(phase='smoke' if smoke else 'measuring',smoke_models_passed=sorted(tasks[i]['family'] for i in passed),completed_tasks=len(done),total_tasks=len(tasks),unix=time.time());atomic(HERE/'STATE.json',state)
            except Exception:
                error=traceback.format_exc();print(error,flush=True);state['last_error']=error;atomic(HERE/'STATE.json',state)
                if 'Retry limit' in error:raise
            time.sleep(30)

if __name__=='__main__':main()
