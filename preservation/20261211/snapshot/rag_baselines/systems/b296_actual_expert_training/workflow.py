"""Resume missing FIT expert stages without changing prompts or token caps."""
import fcntl,hashlib,json,subprocess
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b292_trained_source_critic.workflow import queue
HERE=ROOT/'experiments/b296_actual_expert_training'

def main():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=json.loads((HERE/'STATE.json').read_text());active=queue();rows=read(HERE/'INPUTS.jsonl');counts={};pending=[]
        for task in range(12):
            family=['q3','q35','gemma4_e4b'][task//4];part=task%4;ids=[r['id'] for i,r in enumerate(rows) if part*8<=i%32<(part+1)*8]
            def ready(qid):
                p=HERE/'records'/family/(hashlib.sha256(qid.encode()).hexdigest()+'.json')
                return p.exists() and json.loads(p.read_text()).get('complete',False)
            done=sum(map(ready,ids));counts[str(task)]=dict(family=family,complete=done,expected=len(ids))
            if done==len(ids) or any(j+'_'+str(task) in active for j in state['collection_jobs']):continue
            for j in state['collection_jobs']:
                status=subprocess.check_output(['sacct','-X','-n','-j',j+'_'+str(task),'--format=State','--parsable2'],text=True)
                if any(word in status for word in ['FAILED','OUT_OF_MEMORY','CANCELLED']):
                    state.update(phase='worker_error_requires_inspection',worker=j+'_'+str(task),accounting=status,counts=counts);atomic(HERE/'STATE.json',state);return
            pending.append(task)
        state['counts']=counts
        if pending:
            with (ROOT/'experiments/FRONTIER_SUBMISSION.lock').open('a') as submission:
                fcntl.flock(submission,fcntl.LOCK_EX);slots=max(0,20-len(queue()));tasks=pending[:slots]
                if tasks:
                    job=subprocess.check_output(['sbatch','--parsable','--array='+','.join(map(str,tasks)),str(HERE/'frontier/collect.sbatch')],text=True).strip().split(';')[0];state['collection_jobs'].append(job);print(json.dumps(dict(submitted=job,tasks=tasks)),flush=True)
        if all(v['complete']==v['expected'] for v in counts.values()):
            from systems.b296_actual_expert_training.primary import prepare as primary
            from systems.b296_actual_expert_training.source_audit import prepare as source
            primary();source();state['phase']='actual_expert_outputs_complete_source_annotation_and_feature_checks_pending'
        else:state['phase']='resumable_actual_fit_expert_outputs_no_weight_updates_yet'
        atomic(HERE/'STATE.json',state)


if __name__=='__main__':main()
