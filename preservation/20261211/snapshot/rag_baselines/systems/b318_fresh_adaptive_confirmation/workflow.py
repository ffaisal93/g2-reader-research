"""Finite read-only confirmation continuation, global expanded-job cap20."""
import fcntl,json,os,subprocess,sys,time,hashlib
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b292_trained_source_critic.workflow import queue
from systems.b318_fresh_adaptive_confirmation.reserve import HERE
FAMILIES=['q3','q35','gemma4_e4b']
def submit(script,tasks):
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if len(queue())+len(tasks)>20:return None
        env=os.environ.copy();env['TMPDIR']='/tmp';job=subprocess.check_output(['sbatch','--parsable','--partition=batch','--array='+','.join(map(str,tasks)),str(HERE/'frontier'/script)],env=env,text=True).strip().split(';')[0];print(json.dumps(dict(submitted=job,script=script,tasks=tasks)),flush=True);return job
def active(jobs,q):return any(uid==j or uid.startswith(j+'_') for j in jobs for uid in q)
def healthy(jobs):
    for j in jobs:
        states=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State%35','--parsable2'],text=True)
        assert not any(k in states for k in ['FAILED','OUT_OF_MEMORY','NODE_FAIL','CANCELLED']),dict(job=j,states=states)
def run(module,phase):subprocess.run([sys.executable,'-m',module,phase],check=True,cwd=ROOT)
def step():
    path=HERE/'WORKFLOW_STATE.json';s=json.loads(path.read_text()) if path.exists() else dict(collect=[],grade=[]);q=queue();ing=json.loads((HERE/'INGESTION_JOBS.json').read_text())
    if not (HERE/'splits/confirmation/INGESTION_READY.json').exists():
        if not active(ing['retrieve'],q):healthy(ing['retrieve']);raise RuntimeError('Retrieval finished without finalized source inputs; inspect before continuation')
        s.update(phase='source_retrieval',unix=time.time());atomic(path,s);return False
    if not (HERE/'INPUTS.jsonl').exists():run('systems.b318_fresh_adaptive_confirmation.collect','prepare')
    # No confirmation outcomes enter this gate, policy, or thresholds.
    dev=json.loads((ROOT/'experiments/b317_shared_adaptive_serving/RESULTS_native.json').read_text());assert not dev['incomplete'];assert all(v['all_parity_checks_pass'] and v['adaptive_matches_best_fixed_avg3'] and all(v['mean_timing']['adaptive_vs_reference'][m]['actual_source_component_bootstrap']['ci95_percent'][0]>0 for m in ['wall_seconds','gpu_seconds']) for v in dev['models'].values())
    rows=read(HERE/'INPUTS.jsonl');pending=[];counts={}
    for task in range(12):
        family=FAMILIES[task//4];node=task%4;assigned=[r for i,r in enumerate(rows) if (i%16)//4==node];missing=0
        for r in assigned:
            p=HERE/'records'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');missing+=not p.exists() or not json.loads(p.read_text()).get('complete')
        if missing:pending.append(task)
    for f in FAMILIES:counts[f]=sum(json.loads(p.read_text()).get('complete',False) for p in (HERE/'records'/f).glob('*.json'))
    preparation=HERE/'teacher/PRIMARY_PREPARATION.json'
    if sum(counts.values()) and (not preparation.exists() or json.loads(preparation.read_text())['groups']!=sum(counts.values())):run('systems.b318_fresh_adaptive_confirmation.primary','prepare')
    if preparation.exists():
        requests=read(HERE/'teacher/primary_inputs.jsonl');ungraded=[r for r in requests if not (HERE/'teacher/primary'/(r['uid']+'.json')).exists()]
        if ungraded and not active(s['grade'],q):
            healthy(s['grade']);assert len(s['grade'])<4;j=submit('grade.sbatch',sorted({int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%2 for r in ungraded}))
            if j:s['grade'].append(j)
    if pending:
        if not active(s['collect'],q):
            healthy(s['collect']);assert len(s['collect'])<4,'Inspect unexpectedly slow collection rather than repeating indefinitely';j=submit('collect.sbatch',pending)
            if j:s['collect'].append(j)
        s.update(phase='frozen_actual_confirmation_collection',counts=counts,unix=time.time());atomic(path,s);return False
    if not (HERE/'teacher/PRIMARY_PREPARATION.json').exists():run('systems.b318_fresh_adaptive_confirmation.primary','prepare')
    requests=read(HERE/'teacher/primary_inputs.jsonl');missing=[r for r in requests if not (HERE/'teacher/primary'/(r['uid']+'.json')).exists()]
    if missing:
        if not active(s['grade'],q):
            healthy(s['grade']);assert len(s['grade'])<4,'Inspect unresolved teacher labels';j=submit('grade.sbatch',sorted({int(hashlib.sha256(r['id'].encode()).hexdigest(),16)%2 for r in missing}))
            if j:s['grade'].append(j)
        s.update(phase='anonymous_offline_confirmation_grading',counts=counts,labels_remaining=len(missing),unix=time.time());atomic(path,s);return False
    run('systems.b318_fresh_adaptive_confirmation.report','report');s.update(phase='confirmation_complete_review_results',unix=time.time());atomic(path,s);return True
def main():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not step():time.sleep(20)
if __name__=='__main__':main()
