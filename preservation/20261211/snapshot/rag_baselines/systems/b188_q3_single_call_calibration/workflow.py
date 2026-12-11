import json,time
from pathlib import Path
from systems.b188_q3_single_call_calibration.run import HERE
from systems.b188_q3_single_call_calibration.grade import prepare,report
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b158_native_continuation_value.workflow import run

def main():
    while True:
        q=queue();s=json.loads((HERE/'JOBS.json').read_text());count=len(list((HERE/'records/q3').glob('*.json')))
        if count==128:
            if not (HERE/'teacher/PREPARATION.json').exists():prepare()
            req=read(HERE/'teacher/primary_inputs.jsonl')
            if all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in req):report();return
            j=s.get('grading');active=j and any(v[0]==j or v[0].startswith(j+'_') for v in q)
            if not active:
                if j:assert 'FAILED' not in run(['sacct','-n','-X','-j',j,'--format=State','--parsable2'])
                template=Path('experiments/b181_answer_evidence_boundary/frontier/grade.sbatch').read_text().replace('b181_answer_evidence_boundary','b188_q3_single_call_calibration').replace('answer-evidence-fit-grades','joint-qa-development-grades')
                (HERE/'frontier/grade.sbatch').write_text(template);j=submit(str(HERE/'frontier/grade.sbatch'),[0])
                if j:s['grading']=j;atomic(HERE/'JOBS.json',s)
        elif not any(any(v[0].startswith(j+'_') for j in s['generation']) for v in q):
            for j in s['generation']:assert 'FAILED' not in run(['sacct','-n','-X','-j',j,'--format=State','--parsable2'])
            j=submit(str(HERE/'frontier/run.sbatch'),[0,1,2,3])
            if j:s['generation'].append(j);atomic(HERE/'JOBS.json',s)
        time.sleep(25)
if __name__=='__main__':main()
