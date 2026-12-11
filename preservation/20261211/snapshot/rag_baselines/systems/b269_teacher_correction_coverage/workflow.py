"""Complete FIT-only teacher demonstrations; resumable short jobs."""
import json, runpy, subprocess, time
from systems.b269_teacher_correction_coverage.run import HERE
from systems.b156_native_source_clean_policy.native import read, atomic
from systems.b159_native_refinement_value.workflow import queue, submit
from systems.b152_repair_coverage.workflow import route_own

def main():
    path=HERE/'JOBS.json';state=json.loads(path.read_text())
    rows=read(HERE/'INPUTS.jsonl')
    def done(task):return all((HERE/'records'/r['id']/'COMPLETE.json').exists() for r in rows[task::4])
    while not all(done(t) for t in range(4)):
        active={v[0] for v in queue()};missing=[]
        for task in range(4):
            if done(task) or any(j+'_'+str(task) in active for j in state['teacher']):continue
            for job in state['teacher']:
                status=subprocess.check_output(['sacct','-n','-X','-j',job+'_'+str(task),'--format=State','--parsable2'],text=True)
                assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),(job,task,status)
            missing.append(task)
        if missing and len(active)<20:
            job=submit(str(HERE/'frontier/teacher.sbatch'),missing[:20-len(active)])
            if job:state['teacher'].append(job)
        route_own(state['teacher']);state['complete_questions']=sum((HERE/'records'/r['id']/'COMPLETE.json').exists() for r in rows);atomic(path,state);time.sleep(20)
    from systems.b269_teacher_correction_coverage.run import build
    build();state['phase']='dual_verified_correction_targets_ready_no_student_quality_claim';atomic(path,state)

if __name__=='__main__':main()
