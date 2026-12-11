"""Complete source-view diagnostic with at most20 expanded jobs globally."""
import hashlib, json, runpy, subprocess, time
from systems.b274_source_view_operator_probe.run import HERE, FAMILIES
from systems.b156_native_source_clean_policy.native import read, atomic
from systems.b159_native_refinement_value.workflow import queue, submit
from systems.b152_repair_coverage.workflow import route_own

def main():
    path=HERE/'STATE.json';state=json.loads(path.read_text());rows=read(HERE/'INPUTS.jsonl')
    def done(task):
        family=FAMILIES[task];arms=['joint_neutral','text_neutral']+(['joint_visual_priority'] if family=='gemma4_e4b' else []);return all((HERE/'records'/family/arm/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in rows for arm in arms)
    while not all(done(t) for t in range(3)):
        active={v[0] for v in queue()};missing=[]
        for task in range(3):
            if done(task) or any(j+'_'+str(task) in active for j in state['collection']):continue
            for j in state['collection']:
                status=subprocess.check_output(['sacct','-n','-X','-j',j+'_'+str(task),'--format=State','--parsable2'],text=True);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),(j,task,status)
            missing.append(task)
        if missing and len(active)<20:
            j=submit(str(HERE/'frontier/collect.sbatch'),missing[:20-len(active)])
            if j:state['collection'].append(j)
        if not state['grading'] and (done(0) or done(1)) and 20-len(queue())>=4:
            j=submit(str(HERE/'frontier/grade.sbatch'),list(range(4)))
            if j:state['grading'].append(j)
        route_own(state['collection']+state['grading']);atomic(path,state);time.sleep(20)
    from systems.b274_source_view_operator_probe import grade
    grade.prepare();primary=read(HERE/'teacher/primary_inputs.jsonl');sources=read(HERE/'teacher/text_source_inputs.jsonl');state['phase']='primary_and_text_source_grading';atomic(path,state)
    while not (all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in primary) and all((HERE/'teacher/text_source'/(r['uid']+'.json')).exists() for r in sources)):
        active={v[0] for v in queue()}
        if not any(any(x.startswith(j+'_') for x in active) for j in state['grading']):
            for j in state['grading']:
                status=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),(j,status)
            j=submit(str(HERE/'frontier/grade.sbatch'),list(range(4)))
            if j:state['grading'].append(j)
        route_own(state['grading']);atomic(path,state);time.sleep(20)
    grade.report();state['phase']='fit_complementarity_diagnostic_complete_no_routing_or_cost_claim';atomic(path,state)

if __name__=='__main__':main()
