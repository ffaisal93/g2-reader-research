"""Resume-safe development orchestration, with a global twenty-job ceiling."""
import fcntl, json, os, subprocess, sys, time
from pathlib import Path
from systems.b155_native_early_policy.reserve import ROOT, HERE
from systems.b155_native_early_policy.native import atomic, read, prepare

FRONTIER=HERE/'frontier';STATE=HERE/'COORDINATOR.json'
def call(args):
    return subprocess.run(args,capture_output=True,text=True,check=True).stdout.strip()

def queue():
    text=call(['squeue','-rh','-u','faisalf','-o','%i'])
    return text.splitlines() if text else []

def submit(name,script,count,extra=(),export=None):
    while True:
        with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if len(queue())+count<=20:
                cmd=['sbatch','--parsable','--partition=batch',*extra]
                if export:cmd+=['--export=ALL,'+','.join(k+'='+v for k,v in export.items())]
                job=call([*cmd,str(FRONTIER/script)]).split(';')[0]
                print(json.dumps(dict(submitted=name,job=job,queued_slots=count)),flush=True)
                return job
        time.sleep(15)

def active(job):
    # Slurm eventually purges completed IDs; querying one then returns an
    # "Invalid job id" error. The current user queue is authoritative here.
    job=str(job)
    return any(i==job or i.startswith(job+'_') for i in queue())

def main():
    HERE.mkdir(exist_ok=True);guard=(HERE/'coordinator.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads(STATE.read_text()) if STATE.exists() else dict(jobs={},completed=[],phase='waiting_for_sources')
    def save():atomic(STATE,state)
    def run_phase(name,script,count,verify,extra=(),export=None):
        if name in state['completed']:return True
        if name not in state['jobs']:
            state['jobs'][name]=submit(name,script,count,extra,export);state['phase']=name;save()
        job=state['jobs'][name]
        if active(job):return False
        if not verify():
            state['phase']='needs_inspection';state['failed_phase']=name;save()
            raise RuntimeError('Job ended without complete expected artifacts: '+name+' job '+job)
        state['completed'].append(name);save();return True
    while True:
        for group,ready,count in [('development','DEVELOPMENT_DOWNLOAD_READY.json',4),('confirmation','CONFIRMATION_DOWNLOAD_READY.json',2)]:
            manifest=HERE/'ingestion'/group/'pdf_manifest.jsonl'
            if (HERE/ready).exists() and not manifest.exists():prepare(group)
            if manifest.exists():
                prefetch=HERE/'PREFETCH_JOB.json'
                if group=='development' and prefetch.exists() and active(json.loads(prefetch.read_text())['job']):
                    continue  # Avoid concurrent writes to a document extraction cache.
                rows=read(manifest)
                def indexed(rows=rows):
                    return all(all((HERE/'embeddings/all'/r['document']/('page_%04d.pt'%i)).exists() for i in range(r['pages'])) for r in rows)
                run_phase(group+'_index','index.sbatch',count,indexed,extra=['--array=0-'+str(count-1)],export={'GROUP':group})
        if 'development_index' in state['completed']:
            for split in ['fit','calibration']:
                run_phase(split+'_retrieve','retrieve.sbatch',1,
                    lambda s=split:(HERE/'splits'/s/'INGESTION_READY.json').exists(),export={'SPLIT':split})
        if 'confirmation_index' in state['completed']:
            run_phase('confirmation_retrieve','retrieve.sbatch',1,
                lambda:(HERE/'splits/confirmation/INGESTION_READY.json').exists(),export={'SPLIT':'confirmation'})
        if all(s+'_retrieve' in state['completed'] for s in ['fit','calibration']):
            def prefixes():
                return all(len(list((HERE/'prefix'/s/f).glob('*.json')))==n for s,n in [('fit',512),('calibration',128)] for f in ['q3','q35','gemma4_e4b'])
            if 'prefix' in state['jobs']:
                complete_families={i for i,f in enumerate(['q3','q35','gemma4_e4b']) if all(len(list((HERE/'prefix'/s/f).glob('*.json')))==n for s,n in [('fit',512),('calibration',128)])}
                for item in call(['squeue','-rh','-u','faisalf','-o','%i|%T']).splitlines():
                    job,condition=item.split('|')
                    if condition=='PENDING' and job.startswith(state['jobs']['prefix']+'_') and int(job.rsplit('_',1)[1])//5 in complete_families:
                        call(['scancel',job]);print(json.dumps(dict(cancelled_redundant_pending_prefix=job,reason='All640 family prefixes already complete')),flush=True)
            run_phase('prefix','prefix.sbatch',15,prefixes)
        if 'prefix' in state['completed']:
            from systems.b155_native_early_policy.teacher import prepare as prepare_teacher,dataset
            if not (HERE/'teacher/MAP.json').exists():prepare_teacher()
            def labels():
                return all(len(list((HERE/'teacher'/name).glob('*.json')))==len(read(HERE/'teacher'/(name+'_inputs.jsonl'))) for name in ['primary','support'])
            if run_phase('teacher','teacher.sbatch',4,labels):
                if not (HERE/'data/AUDIT.json').exists():dataset()
                for family in ['q3','q35','gemma4_e4b']:
                    run_phase('train_'+family,'train.sbatch',1,
                        lambda f=family:(HERE/'checkpoints'/f/'adapter/TRAINING_RESULT.json').exists() and len(list((HERE/'calibration'/f).glob('*.json')))==128,
                        export={'FAMILY':family})
        if all('train_'+f in state['completed'] for f in ['q3','q35','gemma4_e4b']):
            from systems.b155_native_early_policy.calibrate import main as calibrate
            if not (HERE/'calibrated/SELECTION.json').exists():calibrate()
            for split,n in [('calibration',128),('confirmation',200)]:
                base=HERE/('calibration_serving' if split=='calibration' else 'confirmation')
                if split=='confirmation':
                    result=HERE/'calibration_serving/RESULTS.json'
                    if not result.exists():break
                    if not json.loads(result.read_text())['all_model_point_targets_met']:
                        state['phase']='measured_native_calibration_failed_test_untouched';save();return
                    if not (HERE/'splits/confirmation/INGESTION_READY.json').exists():break
                    if not (HERE/'frozen/FINAL_FREEZE.json').exists():
                        from systems.b155_native_early_policy.freeze import main as freeze
                        freeze()
                def timing_ready(base=base,n=n):
                    return all(len(list((base/'timing'/f).glob('*.json')))==n for f in ['q3','q35','gemma4_e4b'])
                time_override=['--time=00:30:00'] if split=='confirmation' else []
                if run_phase(split+'_serving','serve.sbatch',20,timing_ready,extra=time_override,export={'SPLIT':split}):
                    from systems.b155_native_early_policy.report import prepare as prepare_report,report
                    if not (base/'canonical/MANIFEST.json').exists():prepare_report(split)
                    def graded(base=base):
                        m=json.loads((base/'canonical/MANIFEST.json').read_text())
                        p=json.loads((base/'paired/MANIFEST.json').read_text())
                        return all((base/'canonical/judgments'/('anonymous__'+u+'.json')).exists() for u in m['missing']) and all((base/'paired/judgments'/(u+'.json')).exists() for u in p['missing'])
                    if run_phase(split+'_grades','grade.sbatch',4,graded,export={'SPLIT':split}):
                        if not (base/'RESULTS.json').exists():report(split)
                        if split=='confirmation':
                            state['phase']='confirmation_complete';state['success_demonstrated']=json.loads((base/'RESULTS.json').read_text())['success_demonstrated'];save();return
        from systems.b152_repair_coverage.workflow import route_own
        with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);route_own(list(state['jobs'].values()))
        save();time.sleep(20)

if __name__=='__main__':main()
