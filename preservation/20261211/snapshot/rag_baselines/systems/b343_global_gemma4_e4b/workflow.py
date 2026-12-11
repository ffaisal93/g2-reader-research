"""Smoke -> corpus initialization -> three global passes -> QA -> grading."""
import fcntl,json,os,subprocess,time,traceback
from systems.b343_global_gemma4_e4b.common import *
from systems.b337_g2_qwen3vl32b.workflow import queue


def submit(state,name,indices,cpu=False,iteration=0):
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        current=queue();gpu=[r for r in current if 'gpu' in r[2].lower()]
        free=max(0,25-len(gpu)) if not cpu else max(0,25-len([r for r in current if 'gpu' not in r[2].lower()]))
        indices=indices[:free]
        if not indices:return
        options=[]
        if not cpu and not any('extended' in r[3].split(',') for r in gpu):options=['--partition=extended'];indices=indices[:1]
        script='cpu.sbatch' if cpu else ('grade.sbatch' if name=='grade' else 'batch.sbatch')
        phase='nodes' if name.startswith('nodes') else name
        command=['sbatch','--parsable',*options,'--export=ALL,G2_PHASE='+phase+',G2_ITERATION='+str(iteration),'--array='+','.join(map(str,indices)),str(HERE/'frontier'/script)]
        result=subprocess.run(command,text=True,capture_output=True)
        if result.returncode:raise RuntimeError('Submission failed: '+result.stderr)
        state.setdefault('submissions',[]).append(dict(stage=name,indices=indices,job=result.stdout.strip().split(';')[0],unix=time.time(),worker_version=2))
        atomic(HERE/'STATE.json',state)


def stage(state,name,total,done,active,cpu=False,iteration=0):
    history=[s for s in state.get('submissions',[]) if s['stage']==name]
    running={i for s in history for i in s['indices'] if s['job']+'_'+str(i) in active}
    counts={i:sum(i in s['indices'] for s in history) for i in range(total)}
    exhausted=[i for i in range(total) if i not in done and i not in running and counts[i]>=12]
    if exhausted:raise RuntimeError('Retries exhausted: '+name+':'+str(exhausted))
    pending=[i for i in range(total) if i not in done and i not in running]
    pending.sort(key=lambda i:(not bool(counts[i]),counts[i],i))
    if pending:submit(state,name,pending,cpu,iteration)
    return len(done)==total


def completed_batches(iteration,active,state):
    """Derive coverage from checkpoints, including work completed by other jobs."""
    name='nodes_'+str(iteration)
    protected={i*WORKERS+w for s in state.get('submissions',[]) if s['stage']==name and s.get('worker_version',1)<2
        for i in s['indices'] if s['job']+'_'+str(i) in active for w in range(WORKERS)}
    atomic(HERE/'legacy_shards'/(str(iteration)+'.json'),dict(protected_shards=sorted(protected),unix=time.time()))
    manifest=HERE/'MANIFEST.json'
    if not manifest.exists():return set()
    n=json.loads(manifest.read_text())['nodes']
    files={int(p.stem) for p in (HERE/'node_parts'/str(iteration)).glob('*.json') if p.stem.isdigit()}
    complete_workers={shard for shard in range(BATCHES*WORKERS) if all(i in files for i in range(shard,n,BATCHES*WORKERS))}
    for shard in complete_workers:
        path=HERE/'done'/(name+'_'+str(shard//WORKERS)+'_'+str(shard%WORKERS)+'.json')
        if not path.exists():atomic(path,dict(complete=True,derived_from_node_checkpoints=True))
    return {batch for batch in range(BATCHES) if all(batch*WORKERS+w in complete_workers for w in range(WORKERS))}

def step(state):
    dependency=ROOT/'experiments/b340_global_content_graph/QA_GENERATION_READY.json'
    if not dependency.exists() or not json.loads(dependency.read_text()).get('complete'):
        state.update(phase='waiting_for_32b_answer_generation',dependency=str(dependency));return False
    current=queue();active={r[0] for r in current}
    if not (HERE/'SMOKE_PASS.json').exists():
        state['phase']='end_to_end_smoke'
        stage(state,'smoke',1,set(),active);return False
    state.setdefault('ingestion_started_unix',time.time())
    for iteration in range(4):
        name='nodes_'+str(iteration)
        done=completed_batches(iteration,active,state)
        state['phase']='graph_initialization' if iteration==0 else 'global_graph_evolution_'+str(iteration)
        state['iteration']=iteration;state['completed_node_batches']=len(done);state['node_batches']=BATCHES
        if not stage(state,name,BATCHES,done,active,iteration=iteration):return False
        if not (graph_dir(iteration)/'COMPLETE.json').exists():
            state['phase']='merge_and_global_neighbors_'+str(iteration)
            stage(state,'merge_'+str(iteration),1,set(),active,cpu=True,iteration=iteration);return False
    if not (HERE/'INGESTION_TIMING.json').exists():
        from systems.b343_global_gemma4_e4b.audit import ingestion_timing
        ingestion_timing()
    state.setdefault('ingestion_finished_unix',time.time())
    state['phase']='full_qa_generation'
    done={i for i in range(BATCHES) if all((HERE/'done'/('full_'+str(i)+'_'+str(w)+'.json')).exists() for w in range(WORKERS))}
    if not stage(state,'full',BATCHES,done,active):return False
    from systems.b343_global_gemma4_e4b.grade import prepare
    if not (HERE/'teacher/PREPARATION.json').exists():prepare()
    state['phase']='offline_grading'
    done={i for i in range(8) if (HERE/'teacher'/('COMPLETE_'+str(i)+'.json')).exists()}
    if not stage(state,'grade',8,done,active):return False
    from systems.b343_global_gemma4_e4b.audit import main as audit
    audit();state['phase']='complete';return True


def main():
    from systems.b343_global_gemma4_e4b.report import main as report
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            state=json.loads((HERE/'STATE.json').read_text())
            if state.get('phase')=='paused_by_user':return
            try:complete=step(state)
            except Exception:
                error=traceback.format_exc();print(error,flush=True);state.update(last_error=error,last_error_unix=time.time());complete=False
                if 'Retries exhausted' in error:
                    state['phase']='needs_repair';atomic(HERE/'STATE.json',state);report(state);raise
            state['unix']=time.time();atomic(HERE/'STATE.json',state);report(state)
            if complete:return
            time.sleep(30)
if __name__=='__main__':main()
