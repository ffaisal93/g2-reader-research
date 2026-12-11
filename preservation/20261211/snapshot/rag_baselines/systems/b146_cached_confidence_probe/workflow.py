"""Resume only missing training states, grade offline, then fit/freeze automatically."""
import fcntl,hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b146_cached_confidence_probe';FAMILIES=['q3','q35','gemma4_e4b'];MODES=['direct','text','reference_prefix']
def save(name,v):
    p=HERE/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def queue():return [l.split('|',2) for l in subprocess.check_output(['squeue','-rh','-u','faisalf','-o','%i|%T|%j'],text=True).splitlines() if l.strip()]
def main():
    rows=list(map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()));jobs=json.loads((HERE/'WORKFLOW_JOBS.json').read_text()) if (HERE/'WORKFLOW_JOBS.json').exists() else {'generation_arrays':['5805421'],'attempts':{str(i):1 for i in range(15)}}
    def count(f,m):return len(list((HERE/'development'/f/m).glob('*.json')))
    while True:
        counts={f:{m:count(f,m) for m in MODES} for f in FAMILIES};q=queue();own=[j for j in q if j[0].split('_')[0] in jobs['generation_arrays']];save('STATUS.json',{'phase':'training_candidates_generating','counts':counts,'required_each':len(rows),'user_jobs':len(q),'active_own_generation_jobs':len(own),'quality_success_demonstrated':False,'updated_unix':time.time()});print(json.dumps({'counts':counts,'active':len(own)}),flush=True)
        if all(v==len(rows) for c in counts.values() for v in c.values()):break
        if len(q)>20:
            for j in [j for j in own if j[1]=='PENDING'][:len(q)-20]:subprocess.run(['scancel',j[0]],check=True)
            time.sleep(30);continue
        active={int(j[0].rsplit('_',1)[1]) for j in own if '_' in j[0] and j[0].rsplit('_',1)[1].isdigit()};missing=[]
        for task in range(15):
            if task in active:continue
            f=FAMILIES[task//5];assigned=[r for i,r in enumerate(rows) if (i%40)//8==task%5]
            if any(not (HERE/'development'/f/m/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() or not (HERE/'development'/f/m/(hashlib.sha256(r['id'].encode()).hexdigest()+'.npz')).exists() for r in assigned for m in MODES):missing.append(task)
        if missing:
            with open(ROOT/'experiments/FRONTIER_SUBMISSION.lock','a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX);tasks=missing[:max(0,20-len(queue()))]
                if tasks:
                    assert all(jobs['attempts'][str(t)]<4 for t in tasks),('Repeated missing-state failures',tasks)
                    job=subprocess.check_output(['sbatch','--parsable','--qos=normal','--array='+','.join(map(str,tasks)),'--time=00:10:00',str(HERE/'frontier/collect.sbatch')],text=True).strip().split(';')[0];jobs['generation_arrays'].append(job)
                    for t in tasks:jobs['attempts'][str(t)]+=1
                    save('WORKFLOW_JOBS.json',jobs);print('Resume missing states only',job,tasks,flush=True)
        time.sleep(30)
    subprocess.run([sys.executable,'-m','systems.b146_cached_confidence_probe.labels'],cwd=ROOT,check=True)
    for attempt in range(3):
        missing=json.loads((HERE/'primary/MANIFEST.json').read_text())['missing']
        if not missing:break
        active=[j for j in queue() if j[0].split('_')[0] in jobs.get('label_arrays',[])]
        if not active:
            sources=list(map(json.loads,(HERE/'primary/diagnostic.jsonl').read_text().splitlines()));need=set(missing);shards=sorted({i%4 for i,r in enumerate(sources) if r['question_id'] in need})
            while True:
                with open(ROOT/'experiments/FRONTIER_SUBMISSION.lock','a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    if len(queue())+len(shards)<=20:
                        job=subprocess.check_output(['sbatch','--parsable','--array='+','.join(map(str,shards)),str(HERE/'frontier/judge.sbatch')],text=True).strip().split(';')[0];jobs.setdefault('label_arrays',[]).append(job);save('WORKFLOW_JOBS.json',jobs);break
                time.sleep(30)
        save('STATUS.json',{'phase':'offline_training_grading','jobs':jobs['label_arrays'],'missing_training_labels':len(missing),'evaluation_records_used':False,'quality_success_demonstrated':False,'updated_unix':time.time()})
        while any(j[0].split('_')[0] in jobs['label_arrays'] for j in queue()):time.sleep(30)
        subprocess.run([sys.executable,'-m','systems.b146_cached_confidence_probe.labels'],cwd=ROOT,check=True)
    assert not json.loads((HERE/'primary/MANIFEST.json').read_text())['missing'],'Training grading incomplete'
    subprocess.run([sys.executable,'-m','systems.b146_cached_confidence_probe.learn'],cwd=ROOT,check=True)
    ready=json.loads((HERE/'frozen/READY.json').read_text());save('STATUS.json',{'phase':'frozen_calibration_scored','all_models_validation_promising':ready['all_models_validation_promising'],'quality_success_demonstrated':False,'updated_unix':time.time()});print(json.dumps(ready,indent=2),flush=True)
if __name__=='__main__':main()
