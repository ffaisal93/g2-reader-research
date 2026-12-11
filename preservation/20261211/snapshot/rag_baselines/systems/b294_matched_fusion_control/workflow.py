"""Finite missing-stage resumption and one offline grading stage, limit20."""
import fcntl,hashlib,json,subprocess
from pathlib import Path
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b292_trained_source_critic.workflow import queue
HERE=ROOT/'experiments/b294_matched_fusion_control'

def submit(script,tasks):
    with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if len(queue())+len(tasks)>20:return None
        job=subprocess.check_output(['sbatch','--parsable','--array='+','.join(map(str,tasks)),str(HERE/'frontier'/script)],text=True).strip().split(';')[0]
        print(json.dumps(dict(submitted=job,tasks=tasks,script=script)),flush=True);return job

def main():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=json.loads((HERE/'STATE.json').read_text());active=queue();rows=read(HERE/'INPUTS.jsonl');pending=[];counts={}
        jobs=[j for j in state['collection_jobs'] if j not in state.get('cancelled_legacy_jobs',[])]
        for task in range(6):
            family=['q3','q35','gemma4_e4b'][task//2];part=task%2
            ids=[r['id'] for i,r in enumerate(rows) if part*8<=i%16<(part+1)*8]
            def ready(qid):
                p=HERE/'records'/family/(hashlib.sha256(qid.encode()).hexdigest()+'.json')
                return p.exists() and json.loads(p.read_text()).get('complete',False)
            done=sum(map(ready,ids));counts[str(task)]=dict(family=family,complete=done,expected=len(ids))
            if done==len(ids) or any(j+'_'+str(task) in active for j in jobs):continue
            for j in jobs:
                status=subprocess.check_output(['sacct','-X','-n','-j',j+'_'+str(task),'--format=State','--parsable2'],text=True)
                if any(k in status for k in ['FAILED','OUT_OF_MEMORY','CANCELLED']):
                    state.update(phase='worker_error_requires_inspection',worker=j+'_'+str(task),accounting=status);atomic(HERE/'STATE.json',state);return
            pending.append(task)
        state['counts']=counts
        if pending:
            job=submit('collect.sbatch',pending)
            if job:state['collection_jobs'].append(job)
        complete=all(v['complete']==v['expected'] for v in counts.values())
        if complete:
            from systems.b294_matched_fusion_control.grade import prepare,report
            if not (HERE/'teacher/PREPARATION.json').exists():prepare()
            requests=read(HERE/'teacher/primary_inputs.jsonl');done=sum((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in requests)
            state['primary']=dict(done=done,expected=len(requests))
            if done==len(requests):report();state['phase']='matched_fusion_primary_comparison_complete_no_main_table_change'
            elif not any(j+'_0' in active for j in state.get('grading_jobs',[])):
                job=submit('grade.sbatch',[0])
                if job:state.setdefault('grading_jobs',[]).append(job)
                state['phase']='offline_fusion_grading'
        else:state['phase']='missing_fusion_stages_only_no_new_quality_selection'
        atomic(HERE/'STATE.json',state)


if __name__=='__main__':main()
