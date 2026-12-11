"""Finish the small balanced FIT control and its separate source audit."""
import hashlib, json, subprocess, time
from systems.b277_cached_source_fusion.run import HERE,FAMILIES,selected_rows
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import queue,submit
from systems.b152_repair_coverage.workflow import route_own

def main():
    rows=selected_rows();path=HERE/'STATE.json';state=json.loads(path.read_text());state.setdefault('grading',[])
    def done(f):return all((HERE/'records'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in rows)
    def failed(j):
        v=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True);assert not any(s in v for s in ['FAILED','OUT_OF_MEMORY']),(j,v)
    while not all(done(f) for f in FAMILIES):
        active={r[0] for r in queue()};missing=[]
        for i,f in enumerate(FAMILIES):
            if done(f) or any(j+'_'+str(i) in active for j in state['collection']):continue
            for j in state['collection']:failed(j+'_'+str(i))
            missing.append(i)
        if missing:
            j=submit(str(HERE/'frontier/collect.sbatch'),missing)
            if j:state['collection'].append(j)
        if not state['grading'] and any(done(f) for f in FAMILIES):
            j=submit(str(HERE/'frontier/grade.sbatch'),[0,1])
            if j:state['grading'].append(j)
        route_own(state['collection']+state['grading']);state['complete']={f:sum((HERE/'records'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in rows) for f in FAMILIES};atomic(path,state);time.sleep(20)
    from systems.b277_cached_source_fusion import grade
    grade.prepare();state['phase']='primary_and_source_grading';atomic(path,state)
    expected={name:read(HERE/'teacher'/(name+'_inputs.jsonl')) for name in ['primary','source']}
    while not all((HERE/'teacher'/name/(r['uid']+'.json')).exists() for name,rows in expected.items() for r in rows):
        active={r[0] for r in queue()}
        if not any(any(x.startswith(j+'_') for x in active) for j in state['grading']):
            for j in state['grading']:failed(j)
            j=submit(str(HERE/'frontier/grade.sbatch'),[0,1])
            if j:state['grading'].append(j)
        route_own(state['grading']);atomic(path,state);time.sleep(20)
    grade.report();state['phase']='8FIT_fusion_diagnostic_complete';atomic(path,state)

if __name__=='__main__':main()
