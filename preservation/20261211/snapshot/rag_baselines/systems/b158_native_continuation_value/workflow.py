"""Development-only reference collection under the twenty-job ceiling."""
import fcntl,json,os,shutil,subprocess,time
from systems.b158_native_continuation_value.collect import HERE,ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import atomic

def run(args):
    r=subprocess.run(args,capture_output=True,text=True)
    if r.returncode:
        # Queue snapshots race task completion. Finishing between a PENDING
        # observation and cancellation is a successful no-op, not a failure.
        if args[0]=='scancel' and any(s in r.stderr.lower() for s in ['job has already finished','invalid job id']):return ''
        raise RuntimeError(r.stderr.strip())
    return r.stdout.strip()

def family(task):return 'q3' if task<6 else 'q35' if task<12 else 'gemma4_e4b'

def main():
    HERE.mkdir(parents=True,exist_ok=True);(HERE/'logs').mkdir(exist_ok=True)
    if (HERE/'VISUAL_BACKEND_PARITY_REPAIR.json').exists():
        cleared=json.loads((HERE/'VISUAL_BACKEND_PARITY_CLEARED.json').read_text())
        assert cleared['all_exact'] and cleared['default_backend_cached_raw_prefix_comparisons']==32
    lock=(HERE/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    statepath=HERE/'STATE.json';state=json.loads(statepath.read_text()) if statepath.exists() else dict(attempts=[],phase='prepared')
    # The cancellation belongs to the archived mismatched attempt, not the
    # corrected array now running under a different job ID.
    if state.get('job')!=state.get('collection_job_cancelled'):
        state.pop('all_new_collection_jobs_cancelled',None)
    while True:
        counts={f:len(list((HERE/'reference'/f).glob('*.json'))) for f in ['q3','q35','gemma4_e4b']}
        queue=[line.split('|') for line in run(['squeue','-rh','-u','faisalf','-o','%i|%P|%T']).splitlines() if line.strip()]
        job=state.get('job');own=[r for r in queue if job and r[0].startswith(job+'_')]
        if own:
            accounting=run(['sacct','-n','-X','-j',job,'--format=State','--parsable2'])
            failures=[s for s in accounting.splitlines() if any(v in s for v in ['FAILED','OUT_OF_MEMORY'])]
            if failures:
                run(['scancel',job])
                if state.get('grade_job'):run(['scancel',state['grade_job']])
                state.update(phase='application_failure_inspect_before_resubmission',failed_states=failures);atomic(statepath,state)
                raise RuntimeError('Stopped sibling collection jobs after application failure; inspect preserved diagnostics: '+str(failures))
        for item in own:
            task=int(item[0].rsplit('_',1)[1])
            if counts[family(task)]==128 and item[2]=='PENDING':run(['scancel',item[0]])
        if all(n==128 for n in counts.values()):
            from systems.b158_native_continuation_value.grade import prepare
            from systems.b156_native_source_clean_policy.native import read
            if not (HERE/'teacher/MAP.json').exists():prepare()
            if 'grade_job' not in state:
                with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submission:
                    fcntl.flock(submission,fcntl.LOCK_EX)
                    used=len(run(['squeue','-rh','-u','faisalf','-o','%i']).splitlines())
                    if used+2<=20:
                        state['grade_job']=run(['sbatch','--parsable','--partition=batch',str(HERE/'frontier/grade.sbatch')]).split(';')[0]
                        state.update(phase='anonymous_development_reference_grading',counts=counts);atomic(statepath,state)
                        print(json.dumps(dict(submitted_grading=state['grade_job'],tasks=2)),flush=True)
                time.sleep(5);continue
            grade=state['grade_job'];active_grade=any(r[0].startswith(grade+'_') for r in queue)
            required=read(HERE/'teacher/primary_inputs.jsonl');complete=all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in required)
            if not active_grade:
                if not complete:
                    status=run(['sacct','-n','-X','-j',grade,'--format=State','--parsable2'])
                    conditions=[s.split('|')[0].strip().split()[0].rstrip('+') for s in status.splitlines() if s.strip()]
                    assert conditions and set(conditions)<={'COMPLETED','TIMEOUT','PREEMPTED','NODE_FAIL','BOOT_FAIL'},('Inspect incomplete grading',grade,conditions)
                    state.setdefault('grade_attempts',[]).append(dict(job=grade,states=conditions));del state['grade_job'];atomic(statepath,state);continue
                from systems.b158_native_continuation_value.report import main as report
                report();state.update(phase='relative_value_calibration_ready_confirmation_untouched',counts=counts);atomic(statepath,state);return
            from systems.b152_repair_coverage.workflow import route_own
            route_own([grade]);time.sleep(20);continue
        if not own:
            if job:
                result=run(['sacct','-n','-X','-j',job,'--format=State','--parsable2']);conditions=[s.split('|')[0].strip().split()[0].rstrip('+') for s in result.splitlines() if s.strip()]
                assert conditions and set(conditions)<={'COMPLETED','TIMEOUT','PREEMPTED','NODE_FAIL','BOOT_FAIL','CANCELLED'},('Inspect application failure before retry',job,conditions)
                state['attempts'].append(dict(job=job,states=conditions,counts=counts))
                if (HERE/'claims').exists():shutil.rmtree(HERE/'claims')
                del state['job'];atomic(statepath,state)
            tasks=[i for i in range(20) if counts[family(i)]<128]
            with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submission:
                fcntl.flock(submission,fcntl.LOCK_EX)
                used=len(run(['squeue','-rh','-u','faisalf','-o','%i']).splitlines())
                if used+len(tasks)<=20:
                    job=run(['sbatch','--parsable','--partition=batch','--array='+','.join(map(str,tasks)),str(HERE/'frontier/collect.sbatch')]).split(';')[0]
                    state.update(job=job,phase='collecting_unchanged_development_references');atomic(statepath,state)
                    print(json.dumps(dict(submitted=job,tasks=len(tasks),no_confirmation_access=True)),flush=True)
            time.sleep(5);continue
        occupied={r[1] for r in queue};pending=[r for r in own if r[2]=='PENDING'];active={family(int(r[0].rsplit('_',1)[1])) for r in own if r[2]=='RUNNING'}
        for partition,qos in [('service','develop'),('extended','normal')]:
            if partition in occupied or not pending:continue
            pending.sort(key=lambda r:(family(int(r[0].rsplit('_',1)[1])) in active,counts[family(int(r[0].rsplit('_',1)[1]))],int(r[0].rsplit('_',1)[1])))
            item=pending.pop(0)
            routed=subprocess.run(['scontrol','update','JobId='+item[0],'Partition='+partition,'QOS='+qos],capture_output=True,text=True)
            if routed.returncode:
                if any(s in routed.stderr.lower() for s in ['job has already finished','invalid job id','invalid job state']):continue
                raise RuntimeError(routed.stderr.strip())
            active.add(family(int(item[0].rsplit('_',1)[1])))
            print(json.dumps(dict(routed=item[0],partition=partition)),flush=True)
        state['counts']=counts;atomic(statepath,state);time.sleep(20)

if __name__=='__main__':main()
