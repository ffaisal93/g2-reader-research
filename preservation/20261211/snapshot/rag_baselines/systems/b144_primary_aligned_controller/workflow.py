"""Schedule frozen-policy confirmation and controls within the shared 20-job cap."""
import fcntl,hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');EXP=ROOT/'experiments/b144_primary_aligned_controller';FAMILIES=['q3','q35','gemma4_e4b']
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def save(name,value):
    p=EXP/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
def queue():return [r.split('|',2) for r in subprocess.check_output(['squeue','-rh','-u','faisalf','-o','%i|%T|%j'],text=True).splitlines() if r.strip()]
def run(module,*args):subprocess.run([sys.executable,'-m',module,*args],cwd=ROOT,check=True)
def main():
    while not (EXP/'frozen/READY.json').exists():time.sleep(20)
    ready=json.loads((EXP/'frozen/READY.json').read_text())
    if not ready['all_models_promising']:
        save('STATUS.json',{'phase':'development_not_promising','reserved_test_outcomes_generated':False,'models':ready['models']});return
    for f in FAMILIES:
        for n in ['early','join']:assert hashlib.sha256((EXP/'frozen'/f/(n+'.joblib')).read_bytes()).hexdigest()==ready['artifact_sha256'][f][n]
    assert hashlib.sha256((ROOT/'systems/b144_primary_aligned_controller/runtime.py').read_bytes()).hexdigest()==ready['runtime_sha256']
    rows=read(EXP/'data/test/generation.jsonl');expected={}
    for kind,salt,mod,nodes in [('generation','b141-frozen-serving-v1',24,6),('static','matched-static-v1',16,2)]:
        ordered=sorted(rows,key=lambda r:hashlib.sha256((salt+r['id']).encode()).hexdigest());width=mod//nodes
        for f,family in enumerate(FAMILIES):
            for node in range(nodes):expected[(kind,f*nodes+node)]=[EXP/('confirmation/timing' if kind=='generation' else 'confirmation/static')/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json') for n,r in enumerate(ordered) if (n%mod)//width==node]
    state=json.loads((EXP/'JOBS.json').read_text());arrays=state.setdefault('confirmation_arrays',[]);attempts=state.setdefault('confirmation_attempts',{})
    while True:
        q=queue();byjob={a['job']:a for a in arrays};own=[j for j in q if j[0].split('_')[0] in byjob];active={(byjob[j[0].split('_')[0]]['kind'],int(j[0].split('_')[-1])) for j in own if j[0].split('_')[-1].isdigit()};counts={kind:{f:len(list((EXP/path/f).glob('*.json'))) for f in FAMILIES} for kind,path in [('generation','confirmation/timing'),('static','confirmation/static')]}
        save('STATUS.json',{'phase':'frozen_native_confirmation','counts':counts,'expected_per_model':len(rows),'user_jobs':len(q),'own_active':len(own),'updated_unix':time.time()});print(json.dumps(counts),flush=True)
        if all(p.exists() for files in expected.values() for p in files):break
        if len(q)>20:
            for j in [j for j in own if j[1]=='PENDING'][:len(q)-20]:subprocess.run(['scancel',j[0]],check=True)
            time.sleep(30);continue
        for kind in ['generation','static']:
            missing=[t for (k,t),files in expected.items() if k==kind and (k,t) not in active and any(not p.exists() for p in files)]
            if not missing:continue
            with open(ROOT/'experiments/FRONTIER_SUBMISSION.lock','a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX);slots=20-len(queue());tasks=missing[:max(0,slots)]
                if tasks:
                    assert all(attempts.get(kind+str(t),0)<4 for t in tasks),('Repeated serving failures',kind,tasks)
                    template='test.sbatch' if kind=='generation' else 'static.sbatch';job=subprocess.check_output(['sbatch','--parsable','--qos=normal','--array='+','.join(map(str,tasks)),str(EXP/'frontier'/template)],text=True).strip().split(';')[0];arrays.append({'job':job,'kind':kind,'tasks':tasks,'submitted_unix':time.time()})
                    for t in tasks:attempts[kind+str(t)]=attempts.get(kind+str(t),0)+1
                    save('JOBS.json',state);print('Submitted',kind,job,tasks,flush=True)
        time.sleep(30)
    run('systems.b144_primary_aligned_controller.grade','--prepare');run('systems.b144_primary_aligned_controller.paired','--prepare')
    existing=set(state.get('test_judge_jobs',[]))
    while any(j[0].split('_')[0] in existing for j in queue()):time.sleep(30)
    run('systems.b144_primary_aligned_controller.grade','--prepare');run('systems.b144_primary_aligned_controller.paired','--prepare')
    for attempt in range(3):
        primary=json.loads((EXP/'confirmation/canonical/MANIFEST.json').read_text());secondary=json.loads((EXP/'confirmation/paired/MANIFEST.json').read_text())
        if not primary['missing'] and not secondary['missing']:break
        while True:
            with open(ROOT/'experiments/FRONTIER_SUBMISSION.lock','a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if len(queue())<20:
                    job=subprocess.check_output(['sbatch','--parsable','--qos=normal',str(EXP/'frontier/test_judge.sbatch')],text=True).strip().split(';')[0];state.setdefault('test_judge_jobs',[]).append(job);save('JOBS.json',state);break
            time.sleep(30)
        save('STATUS.json',{'phase':'offline_blind_judging','job':job,'primary_missing':len(primary['missing']),'paired_missing':len(secondary['missing']),'updated_unix':time.time()})
        while any(j[0].split('_')[0]==job for j in queue()):time.sleep(30)
        run('systems.b144_primary_aligned_controller.grade','--prepare');run('systems.b144_primary_aligned_controller.paired','--prepare')
    run('systems.b144_primary_aligned_controller.report');run('systems.b144_primary_aligned_controller.paired','--report')
    primary=json.loads((EXP/'confirmation/RESULTS.json').read_text());secondary=json.loads((EXP/'confirmation/paired/RESULTS.json').read_text());save('STATUS.json',{'phase':'scored','primary_targets_met':primary['all_model_point_targets_met'],'paired_quality_targets_met':all(r['point_quality_within_1pp'] for r in secondary['models'].values()),'updated_unix':time.time()})
if __name__=='__main__':main()
