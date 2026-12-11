import fcntl,json,time
from pathlib import Path
from systems.b191_joint_first_value.collect import HERE,ROOT
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b158_native_continuation_value.workflow import run

def main():
    lock=(HERE/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        q=queue();state=json.loads((HERE/'JOBS.json').read_text());done={f:all(len(list((HERE/'states'/sp/f).glob('*.json')))==n for sp,n in [('fit',512),('calibration',128)]) for f in ['q3','q35']}
        active=any(any(v[0].startswith(j+'_') for j in state['collection']) for v in q)
        if all(done.values()) and not active:
            from systems.b191_joint_first_value.grade import prepare
            if not (HERE/'teacher/PREPARATION.json').exists():prepare()
            req=read(HERE/'teacher/primary_inputs.jsonl');graded=all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in req)
            live=any(any(v[0].startswith(j+'_') for j in state.get('grading',[])) for v in q)
            if graded and not live:
                from systems.b191_joint_first_value.train import main as train
                train();return
            if not live:
                for j in state.get('grading',[]):
                    status=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2']);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),status
                s=(ROOT/'experiments/b181_answer_evidence_boundary/frontier/grade.sbatch').read_text().replace('b181_answer_evidence_boundary','b191_joint_first_value').replace('answer-evidence-fit-grades','joint-first-fit-value-grades').replace('--num-shards 1','--num-shards 2');(HERE/'frontier/grade.sbatch').write_text(s)
                tasks=list(range(min(2,20-len(q))))
                if tasks:
                    j=submit(str(HERE/'frontier/grade.sbatch'),tasks)
                    if j:state.setdefault('grading',[]).append(j);atomic(HERE/'JOBS.json',state)
        elif not active:
            for j in state['collection']:
                status=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2']);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),status
            tasks=[i for i in range(4) if not done['q3' if i%2==0 else 'q35']][:max(0,20-len(q))]
            if tasks:
                j=submit(str(HERE/'frontier/collect.sbatch'),tasks)
                if j:state['collection'].append(j);atomic(HERE/'JOBS.json',state)
        atomic(HERE/'STATE.json',dict(phase='FIT_CAL_counterfactuals' if not all(done.values()) else 'offline_labels_and_signed_value_fit',complete_families=done,confirmation_outcomes_used=False,verified_success=False));time.sleep(25)
if __name__=='__main__':main()
