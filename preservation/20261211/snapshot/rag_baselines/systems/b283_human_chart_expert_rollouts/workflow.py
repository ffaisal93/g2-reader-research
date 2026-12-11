"""Collect TRAIN outcomes; reuse existing warm label servers when possible."""
import hashlib,json,subprocess,time
from systems.b283_human_chart_expert_rollouts.run import HERE,FAMILIES
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b159_native_refinement_value.workflow import queue,submit
from systems.b152_repair_coverage.workflow import route_own

def main():
    rows=read(HERE/'INPUTS.jsonl');path=HERE/'STATE.json';state=json.loads(path.read_text())
    def done(f):return all((p:=HERE/'records'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() and json.loads(p.read_text()).get('complete') for r in rows)
    def bad(j):
        v=subprocess.check_output(['sacct','-n','-X','-j',j,'--format=State','--parsable2'],text=True);assert not any(x in v for x in ['FAILED','OUT_OF_MEMORY']),(j,v)
    while not all(done(f) for f in FAMILIES):
        active={r[0] for r in queue()};missing=[]
        for i,f in enumerate(FAMILIES):
            if done(f) or any(j+'_'+str(i) in active for j in state['collection']):continue
            for j in state['collection']:bad(j+'_'+str(i))
            missing.append(i)
        if missing:
            j=submit(str(HERE/'frontier/collect.sbatch'),missing)
            if j:state['collection'].append(j)
        route_own(state['collection']);state['complete']={f:sum(json.loads(p.read_text()).get('complete',False) for p in (HERE/'records'/f).glob('*.json')) for f in FAMILIES};atomic(path,state);time.sleep(20)
    from systems.b283_human_chart_expert_rollouts import grade
    grade.prepare();state['phase']='unchanged_primary_train_labels';atomic(path,state);requests=read(HERE/'teacher/primary_inputs.jsonl')
    while not all((HERE/'teacher/primary'/(r['uid']+'.json')).exists() for r in requests):
        active={r[0] for r in queue()};parent=json.loads((ROOT/'experiments/b282_frozen_source_pool_check/STATE.json').read_text());warm=any(any(x.startswith(j+'_') for x in active) for j in parent['grading'])
        if not warm and not any(any(x.startswith(j+'_') for x in active) for j in state['grading']):
            for j in state['grading']:bad(j)
            j=submit(str(HERE/'frontier/grade.sbatch'),[0,1])
            if j:state['grading'].append(j)
        route_own(state['grading']);atomic(path,state);time.sleep(20)
    grade.report();state['complete']={f:128 for f in FAMILIES};state['phase']='human_train_expert_coverage_complete_no_controller_claim';atomic(path,state)

if __name__=='__main__':main()
