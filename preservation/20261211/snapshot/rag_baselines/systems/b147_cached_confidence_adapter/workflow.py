"""Train -> calibration states -> thresholds -> measured calibration, no eval access."""
import fcntl,json,subprocess,sys,time
from pathlib import Path
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');HERE=ROOT/'experiments/b147_cached_confidence_adapter';FAMILIES=['q3','q35','gemma4_e4b'];MODES=['direct','brief','text','reference_prefix']
def save(name,value):
    path=HERE/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def queue():return [r.split('|') for r in subprocess.check_output(['squeue','-rh','-u','faisalf','-o','%i|%T|%j|%P'],text=True).splitlines()]
def use_free_service_slot(jobs):
    # Only listed valid partitions. Respect develop's one-running-job limit,
    # including unrelated jobs from the same user; do not modify those jobs.
    with open(ROOT/'experiments/FRONTIER_SUBMISSION.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for partition,qos in [('service','develop'),('extended','normal')]:
            q=queue()
            if any(partition in v[3].split(',') for v in q):continue
            own={v[0]:v for v in q};candidate=None
            for family in FAMILIES:
                jid=jobs['training'][family]
                if jid in own and own[jid][1]=='PENDING':candidate=jid;break
            if candidate is None:
                for family in FAMILIES:
                    if not (HERE/'checkpoints'/family/'adapter/TRAINING_RESULT.json').exists():continue
                    for v in q:
                        if v[0].split('_')[0]==jobs['calibration'][family] and v[1]=='PENDING':candidate=v[0];break
                    if candidate:break
            if candidate:
                result=subprocess.run(['scontrol','update','JobId='+candidate,'Partition='+partition,'QOS='+qos],capture_output=True,text=True)
                event={'job':candidate,'partition':partition,'qos':qos,'only_when_no_user_job_in_that_partition_is_present':True,'returncode':result.returncode,'stderr':result.stderr,'updated_unix':time.time()}
                with (HERE/'PARTITION_ROUTING.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
                print(json.dumps(event),flush=True)
def main():
    jobs=json.loads((HERE/'JOBS.json').read_text())
    while True:
        use_free_service_slot(jobs)
        counts={f:{m:len(list((HERE/'development'/f/m).glob('*.json'))) for m in MODES} for f in FAMILIES};q=queue();parents=set(jobs['training'].values())|set(jobs['calibration'].values());active=[v for v in q if v[0].split('_')[0] in parents]
        state={'phase':'confidence_training_or_calibration_generation','counts':counts,'required_per_prefix':86,'active_own_jobs':len(active),'total_user_jobs':len(q),'maximum_jobs':20,'evaluation_answers_generated':False,'quality_success_demonstrated':False,'updated_unix':time.time()};save('STATUS.json',state);print(json.dumps(state),flush=True)
        if all(n==86 for v in counts.values() for n in v.values()):break
        if not active:raise RuntimeError('Incomplete training/calibration with no active jobs; inspect recorded logs before retry')
        time.sleep(30)
    for attempt in range(3):
        subprocess.run([sys.executable,'-m','systems.b147_cached_confidence_adapter.extra_labels'],cwd=ROOT,check=True)
        if not json.loads((HERE/'extra_primary/MANIFEST.json').read_text())['missing']:break
        if not any(v[0].split('_')[0] in jobs.get('extra_primary',[]) for v in queue()):
            while True:
                with open(ROOT/'experiments/FRONTIER_SUBMISSION.lock','a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    if len(queue())+2<=20:
                        job=subprocess.check_output(['sbatch','--parsable','--qos=normal',str(HERE/'frontier/extra_judge.sbatch')],text=True).strip().split(';')[0];jobs.setdefault('extra_primary',[]).append(job);save('JOBS.json',jobs);break
                time.sleep(30)
        while any(v[0].split('_')[0] in jobs.get('extra_primary',[]) for v in queue()):
            save('STATUS.json',{'phase':'new_exact_calibration_answer_grading','new_confirmation_untouched':True,'quality_success_demonstrated':False,'updated_unix':time.time()});time.sleep(30)
    subprocess.run([sys.executable,'-m','systems.b147_cached_confidence_adapter.extra_labels'],cwd=ROOT,check=True)
    assert not json.loads((HERE/'extra_primary/MANIFEST.json').read_text())['missing']
    if not (HERE/'frozen/READY.json').exists():subprocess.run([sys.executable,'-m','systems.b147_cached_confidence_adapter.calibrate'],cwd=ROOT,check=True)
    ready=json.loads((HERE/'frozen/READY.json').read_text())
    if not ready.get('all_models_native_measurement_warranted',ready['all_models_validation_promising']):
        save('STATUS.json',{'phase':'calibration_forecast_not_all_promising','models':ready['models'],'quality_success_demonstrated':False,'new_confirmation_untouched':True,'updated_unix':time.time()});return
    if 'calibration_timing' not in jobs:
        while True:
            with open(ROOT/'experiments/FRONTIER_SUBMISSION.lock','a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if len(queue())+10<=20:
                    job=subprocess.check_output(['sbatch','--parsable','--qos=normal',str(HERE/'frontier/calibration.sbatch')],text=True).strip().split(';')[0];jobs['calibration_timing']=job;save('JOBS.json',jobs);break
            time.sleep(30)
    while any(v[0].split('_')[0]==jobs['calibration_timing'] for v in queue()):
        save('STATUS.json',{'phase':'matched_native_calibration_timing','timing_job':jobs['calibration_timing'],'new_confirmation_untouched':True,'quality_success_demonstrated':False,'updated_unix':time.time()});time.sleep(30)
    subprocess.run([sys.executable,'-m','systems.b147_cached_confidence_adapter.calibration_report'],cwd=ROOT,check=True)
    save('STATUS.json',{'phase':'measured_calibration_complete','frozen_for_confirmation':(HERE/'frozen/FINAL_FREEZE.json').exists(),'new_confirmation_untouched':True,'quality_success_demonstrated':False,'updated_unix':time.time()})
if __name__=='__main__':main()
