"""Blind confirmation assessment; never feeds a decision back into policy selection."""
import fcntl,json,time
from pathlib import Path
from systems.b178_solver_prefill_value.data import HERE,ROOT
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import queue,submit
from systems.b158_native_continuation_value.workflow import run

def main():
    lock=(HERE/'assessment_coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=ROOT/'experiments/b189_development_policy_selection/PROTOCOL.json'
    while not protocol.exists() or len(list((HERE/'confirmation_serving/q3').glob('*.json')))!=200:time.sleep(25)
    from systems.b178_solver_prefill_value.confirmation_grade import prepare,report
    if not (HERE/'confirmation_assessment/teacher/PREPARATION.json').exists():prepare()
    from systems.b178_solver_prefill_value.confirmation_paired_grade import prepare as pair_prepare
    pair_prepare()
    folder=HERE/'confirmation_assessment';(folder/'logs').mkdir(exist_ok=True);(folder/'frontier').mkdir(exist_ok=True)
    template=(ROOT/'experiments/b181_answer_evidence_boundary/frontier/grade.sbatch').read_text().replace('b181_answer_evidence_boundary','b178_solver_prefill_value/confirmation_assessment').replace('answer-evidence-fit-grades','native-confirmation-grades')
    template=template.replace('systems.b178_solver_prefill_value/confirmation_assessment.grade','systems.b178_solver_prefill_value.confirmation_grade')
    template+='\n"$PY" -m systems.b178_solver_prefill_value.confirmation_paired_grade judge\n"$PY" -m systems.b178_solver_prefill_value.confirmation_paired_grade report\n'
    (folder/'frontier/grade.sbatch').write_text(template)
    req=read(folder/'teacher/primary_inputs.jsonl');statepath=folder/'JOBS.json';state=json.loads(statepath.read_text()) if statepath.exists() else dict(jobs=[])
    while True:
        q=queue();active=any(any(v[0]==j or v[0].startswith(j+'_') for j in state['jobs']) for v in q)
        complete=all((folder/'teacher/primary'/(r['uid']+'.json')).exists() for r in req) and (HERE/'CONFIRMATION_PAIRED_SENSITIVITY.json').exists()
        if complete and not active:
            # The selection procedure was frozen before these grades existed.
            # Wait for its CAL-only result before printing any test summary.
            while not (ROOT/'experiments/b189_development_policy_selection/DEVELOPMENT_SELECTION.json').exists():time.sleep(25)
            report();return
        if not active:
            for j in state['jobs']:
                status=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2']);assert not any(x in status for x in ['FAILED','OUT_OF_MEMORY']),status
            j=submit(str(folder/'frontier/grade.sbatch'),[0])
            if j:state['jobs'].append(j);atomic(statepath,state)
        time.sleep(25)
if __name__=='__main__':main()
