"""Resume missing serving shards, enforce submission cap, then score frozen heads."""
import fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from systems.b143_clean_adaptive_controller.grade import EXP,OLD,FAMILIES
PROJECT=EXP.parent.parent

def save(name,value):
    p=EXP/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
def queue():
    raw=subprocess.check_output(['squeue','-rh','-u','faisalf','-o','%i|%T|%j'],text=True)
    return [line.split('|',2) for line in raw.splitlines() if line.strip()]
def main():
    state=json.loads((EXP/'JOBS.json').read_text());arrays=state.setdefault('generation_arrays',[state['confirmation_array'].split(';')[0]]);submitted=set(arrays);attempts={str(i):1 for i in range(18)}
    heads=json.loads((EXP/'frozen/READY.json').read_text())['artifact_sha256']
    for family in FAMILIES:
        for name in ['early','join']:assert hashlib.sha256((EXP/'frozen'/family/(name+'.joblib')).read_bytes()).hexdigest()==heads[family][name]
    blocked=set(json.loads((EXP/'DATA_EXCLUSIONS.json').read_text())['excluded_transfer_ids']);rows=[r for r in map(json.loads,(OLD/'natural_transfer/generation.jsonl').read_text().splitlines()) if r['id'] not in blocked];rows=sorted(rows,key=lambda r:hashlib.sha256(('b141-frozen-serving-v1'+r['id']).encode()).hexdigest())
    expected={6*f+node:[hashlib.sha256(r['id'].encode()).hexdigest()+'.json' for n,r in enumerate(rows) if (n%24)//4==node] for f in range(3) for node in range(6)}
    while True:
        counts={f:len(list((EXP/'confirmation/timing'/f).glob('*.json'))) for f in FAMILIES};q=queue();own=[j for j in q if j[0].split('_')[0] in submitted]
        save('STATUS.json',{'phase':'native_parallel_confirmation','counts':counts,'expected_per_model':len(rows),'queued_running_user_jobs':len(q),'our_active_jobs':len(own),'updated_unix':time.time()});print(json.dumps({'counts':counts,'active':len(own),'user_jobs':len(q)}),flush=True)
        if all(n==len(rows) for n in counts.values()):break
        if len(q)>20:
            pending=[j for j in own if j[1]=='PENDING']
            for j in pending[:len(q)-20]:subprocess.run(['scancel',j[0]],check=True)
            time.sleep(30);continue
        active_tasks={int(j[0].split('_')[-1]) for j in own if j[0].split('_')[-1].isdigit()}
        missing=[task for task,files in expected.items() if task not in active_tasks and any(not (EXP/'confirmation/timing'/FAMILIES[task//6]/name).exists() for name in files)]
        if missing:
            with open(PROJECT/'experiments/FRONTIER_SUBMISSION.lock','a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX);slots=20-len(queue());tasks=missing[:max(0,slots)]
                if tasks:
                    assert all(attempts[str(t)]<4 for t in tasks),('Repeated shard failures',tasks)
                    job=subprocess.check_output(['sbatch','--parsable','--qos=normal','--array='+','.join(map(str,tasks)),str(EXP/'frontier/test.sbatch')],text=True).strip().split(';')[0];arrays.append(job);submitted.add(job)
                    for t in tasks:attempts[str(t)]+=1
                    state['attempts']=attempts;save('JOBS.json',state);print('Resubmitted missing shards',job,tasks,flush=True)
        time.sleep(30)
    while True:
        static_counts={f:len(list((EXP/'confirmation/static'/f).glob('*.json'))) for f in FAMILIES}
        if all(n==len(rows) for n in static_counts.values()):break
        save('STATUS.json',{'phase':'matched_static_control','counts':static_counts,'expected_per_model':len(rows),'updated_unix':time.time()})
        static_job=json.loads((EXP/'STATIC_JOBS.json').read_text())['array'].split(';')[0]
        assert any(j[0].split('_')[0]==static_job for j in queue()),('Incomplete matched control',static_counts)
        time.sleep(30)
    subprocess.run([sys.executable,'-m','systems.b143_clean_adaptive_controller.grade','--prepare'],cwd=PROJECT,check=True)
    subprocess.run([sys.executable,'-m','systems.b143_clean_adaptive_controller.paired','--prepare'],cwd=PROJECT,check=True)
    primary=json.loads((EXP/'confirmation/canonical/MANIFEST.json').read_text());secondary=json.loads((EXP/'confirmation/paired/MANIFEST.json').read_text())
    if primary['missing'] or secondary['missing']:
        while True:
            with open(PROJECT/'experiments/FRONTIER_SUBMISSION.lock','a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if len(queue())<20:
                    job=subprocess.check_output(['sbatch','--parsable','--qos=normal',str(EXP/'frontier/judge.sbatch')],text=True).strip().split(';')[0];state['judge_job']=job;save('JOBS.json',state);break
            time.sleep(30)
        save('STATUS.json',{'phase':'offline_blind_judging','judge_job':job,'primary_missing':len(primary['missing']),'paired_missing':len(secondary['missing']),'updated_unix':time.time()})
        while any(j[0].split('_')[0]==job for j in queue()):time.sleep(30)
    subprocess.run([sys.executable,'-m','systems.b143_clean_adaptive_controller.report'],cwd=PROJECT,check=True)
    subprocess.run([sys.executable,'-m','systems.b143_clean_adaptive_controller.paired','--report'],cwd=PROJECT,check=True)
    result=json.loads((EXP/'confirmation/RESULTS.json').read_text());paired=json.loads((EXP/'confirmation/paired/RESULTS.json').read_text());save('STATUS.json',{'phase':'scored','primary_all_model_point_targets_met':result['all_model_point_targets_met'],'paired_all_model_quality_targets_met':all(v['point_quality_within_1pp'] for v in paired['models'].values()),'updated_unix':time.time()})

if __name__=='__main__':main()
