"""Complete the bounded pilots, then assess; no test-set tuning or silent retries."""
import json,time
from pathlib import Path
from systems.b182_compact_location.grade import prepare,report,setup
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import queue,submit
from systems.b158_native_continuation_value.workflow import run

def main():
    while True:
        completed=[];q=queue()
        for kind,mod in [('locator','b182_compact_location'),('joint','b183_joint_cheap_control'),('userlocator','b185_user_compact_location')]:
            here,families,_=setup(kind)
            if (here/'RESULTS.json').exists():completed.append(kind);continue
            counts={f:len(list((here/'records'/f).glob('*.json'))) for f in families}
            if any(n!=32 for n in counts.values()):continue
            if not (here/'teacher/PREPARATION.json').exists():prepare(kind)
            requests=read(here/'teacher/primary_inputs.jsonl')
            if all((here/'teacher/primary'/(r['uid']+'.json')).exists() for r in requests):report(kind);completed.append(kind);continue
            jobfile=here/'GRADE_JOB.json';j=json.loads(jobfile.read_text()).get('job') if jobfile.exists() else None
            if j and any(v[0]==j or v[0].startswith(j+'_') for v in q):continue
            if j:
                states=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2'])
                assert not any(v in states for v in ['FAILED','OUT_OF_MEMORY']),states
            template=Path('experiments/b181_answer_evidence_boundary/frontier/grade.sbatch').read_text().replace('b181_answer_evidence_boundary',mod).replace('answer-evidence-fit-grades',mod+'-grades')
            (here/'frontier/grade.sbatch').write_text(template)
            j=submit(str(here/'frontier/grade.sbatch'),[0]);atomic(jobfile,dict(job=j))
        if len(completed)==3:return
        time.sleep(20)
if __name__=='__main__':main()
