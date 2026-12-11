import fcntl
import socket
import subprocess
import time
import traceback
from systems.b348_selected_draft_refinement.common import *
from systems.b337_g2_qwen3vl32b.workflow import queue


def main():
    from systems.b348_selected_draft_refinement.report import main as report,audit
    tasks=[dict(phase=phase,family=f) for phase in ['generate','score','grade'] for f in BASE_MODELS]
    for i,t in enumerate(tasks):t['id']=i;atomic(HERE/'tasks'/(str(i)+'.json'),t)
    cached_inputs={f:inputs(f) for f in BASE_MODELS}
    def finished(t):
        if t['phase']=='grade':return (HERE/'teacher'/('COMPLETE_'+t['family']+'.json')).exists()
        stage='generation' if t['phase']=='generate' else 'full'
        for row in cached_inputs[t['family']]:
            path=HERE/stage/t['family']/stem(row)
            if not path.exists() or not json.loads(path.read_text()).get('complete'):return False
        return True
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            state=json.loads((HERE/'STATE.json').read_text())
            try:
                done={t['id'] for t in tasks if finished(t)}
                active={r[0] for r in queue()}
                running={i for s in state['submissions'] for i in s['ids'] if s['job']+'_'+str(i) in active}
                attempts={i:sum(i in s['ids'] for s in state['submissions']) for i in range(len(tasks))}
                assert not any(attempts[i]>=6 for i in attempts if i not in done|running),'Retry limit'
                eligible=[i for i in range(len(tasks)) if i not in done|running]
                with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submit_lock:
                    fcntl.flock(submit_lock,fcntl.LOCK_EX)
                    current=[r for r in queue() if 'gpu' in r[2].lower()]
                    ids=eligible[:max(0,25-len(current))]
                    if ids:
                        options=[]
                        if not any('extended' in r[3].split(',') for r in current):options=['--partition=extended'];ids=ids[:1]
                        out=subprocess.run(['sbatch','--parsable',*options,'--array='+','.join(map(str,ids)),str(HERE/'frontier/batch.sbatch')],capture_output=True,text=True)
                        assert out.returncode==0,out.stderr
                        state['submissions'].append(dict(job=out.stdout.strip().split(';')[0],ids=ids,unix=time.time()))
                        atomic(HERE/'STATE.json',state)
                state.update(phase='testing_selected_anchor',completed_tasks=len(done),total_tasks=len(tasks),unix=time.time())
                atomic(HERE/'STATE.json',state)
                if time.time()-state.get('last_report_unix',0)>90 or len(done)==len(tasks):
                    complete=report(state);state['last_report_unix']=time.time();atomic(HERE/'STATE.json',state)
                    if complete and len(done)==len(tasks):
                        audit();state['phase']='complete';atomic(HERE/'STATE.json',state);report(state);return
            except Exception:
                error=traceback.format_exc();print(error,flush=True);state['last_error']=error;atomic(HERE/'STATE.json',state)
                if 'Retry limit' in error:raise
            time.sleep(15)


if __name__=='__main__':main()
