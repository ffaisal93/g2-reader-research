"""Finish frozen-source-pool checks with at most20 expanded jobs globally."""
import hashlib,json,subprocess,time
from systems.b282_frozen_source_pool_check.run import HERE,FAMILIES
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import queue,submit
from systems.b152_repair_coverage.workflow import route_own

def main():
    rows=read(HERE/'INPUTS.jsonl');path=HERE/'STATE.json';state=json.loads(path.read_text());state.setdefault('grading',[])
    def done(task):
        family=FAMILIES[task%3];shards=range((task//3)*8,(task//3+1)*8);part=[r for i,r in enumerate(rows) if i%32 in shards]
        return all((p:=HERE/'records'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() and json.loads(p.read_text()).get('complete') for r in part)
    def bad(j):
        v=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True);assert not any(x in v for x in ['FAILED','OUT_OF_MEMORY']),(j,v)
    while not all(done(i) for i in range(12)):
        active={r[0] for r in queue()};missing=[]
        for i in range(12):
            if done(i) or any(j+'_'+str(i) in active for j in state['collection']):continue
            for j in state['collection']:bad(j+'_'+str(i))
            missing.append(i)
        if missing:
            j=submit(str(HERE/'frontier/collect.sbatch'),missing)
            if j:state['collection'].append(j)
        if not state['grading'] and any((HERE/'records'/f).exists() and any(json.loads(p.read_text()).get('complete') for p in (HERE/'records'/f).glob('*.json')) for f in FAMILIES):
            j=submit(str(HERE/'frontier/grade.sbatch'),[0,1,2,3])
            if j:state['grading'].append(j)
        state['complete']={f:sum(json.loads(p.read_text()).get('complete',False) for p in (HERE/'records'/f).glob('*.json')) for f in FAMILIES};route_own(state['grading']+state['collection']);atomic(path,state);time.sleep(20)
    from systems.b282_frozen_source_pool_check import grade
    grade.prepare();state['phase']='frozen_primary_grading';atomic(path,state);requests=read(HERE/'teacher/primary_inputs.jsonl')
    while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in requests):
        active={r[0] for r in queue()}
        if not any(any(x.startswith(j+'_') for x in active) for j in state['grading']):
            for j in state['grading']:bad(j)
            j=submit(str(HERE/'frontier/grade.sbatch'),[0,1,2,3])
            if j:state['grading'].append(j)
        route_own(state['grading']);atomic(path,state);time.sleep(20)
    grade.report();state['complete']={f:128 for f in FAMILIES};state['phase']='128_source_pool_development_complete_not_serving_or_fresh_confirmation';atomic(path,state)

if __name__=='__main__':main()
