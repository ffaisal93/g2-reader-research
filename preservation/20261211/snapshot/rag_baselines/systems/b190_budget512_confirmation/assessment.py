"""Reuse only identical blinded annotations, then grade any changed answers."""
import json,time
from pathlib import Path
from systems.b190_budget512_confirmation.data import HERE,ROOT
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import queue,submit
from systems.b158_native_continuation_value.workflow import run

def main():
    old=ROOT/'experiments/b178_solver_prefill_value'
    while len(list((HERE/'confirmation_serving/q3').glob('*.json')))!=200 or not (old/'CONFIRMATION_PAIRED_SENSITIVITY.json').exists():time.sleep(25)
    from systems.b190_budget512_confirmation.grade import prepare,report
    from systems.b190_budget512_confirmation.paired_grade import prepare as pp,report as pr
    prepare();pp();folder=HERE/'confirmation_assessment';(folder/'logs').mkdir(exist_ok=True);(folder/'frontier').mkdir(exist_ok=True)
    pairs=json.loads((HERE/'confirmation_paired/INPUTS.json').read_text())['requests'];req=read(folder/'teacher/primary_inputs.jsonl')
    template=(ROOT/'experiments/b181_answer_evidence_boundary/frontier/grade.sbatch').read_text().replace('b181_answer_evidence_boundary','b190_budget512_confirmation/confirmation_assessment').replace('answer-evidence-fit-grades','budget512-confirmation-grades')
    template=template.replace('systems.b190_budget512_confirmation/confirmation_assessment.grade','systems.b190_budget512_confirmation.grade')
    template+='\n"$PY" -m systems.b190_budget512_confirmation.paired_grade judge\n"$PY" -m systems.b190_budget512_confirmation.paired_grade report\n';(folder/'frontier/grade.sbatch').write_text(template)
    statepath=folder/'JOBS.json';state=json.loads(statepath.read_text()) if statepath.exists() else dict(jobs=[])
    while True:
        complete=all((folder/'teacher/primary'/(r['uid']+'.json')).exists() for r in req);pairdone=all((HERE/'confirmation_paired/grades'/(r['uid']+'.json')).exists() for r in pairs)
        if complete and pairdone:
            pr()
            while not (ROOT/'experiments/b189_development_policy_selection/DEVELOPMENT_SELECTION.json').exists():time.sleep(25)
            report();return
        q=queue();active=any(any(v[0]==j or v[0].startswith(j+'_') for j in state['jobs']) for v in q)
        if not active:
            for j in state['jobs']:
                status=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2']);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),status
            j=submit(str(folder/'frontier/grade.sbatch'),[0])
            if j:state['jobs'].append(j);atomic(statepath,state)
        time.sleep(25)
if __name__=='__main__':main()
