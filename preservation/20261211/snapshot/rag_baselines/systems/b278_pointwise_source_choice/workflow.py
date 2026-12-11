"""Complete the frozen pointwise diagnostic, with short resumable jobs."""
import hashlib,json,subprocess,time
from systems.b278_pointwise_source_choice.run import HERE,DATA,FAMILIES
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import queue,submit
from systems.b152_repair_coverage.workflow import route_own

def main():
    rows=read(DATA/'INPUTS.jsonl');path=HERE/'STATE.json';state=json.loads(path.read_text())
    def count(f):return sum((HERE/'records'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in rows)
    while not all(count(f)==64 for f in FAMILIES):
        active={r[0] for r in queue()};missing=[]
        for i,f in enumerate(FAMILIES):
            if count(f)==64 or any(j+'_'+str(i) in active for j in state['collection']):continue
            for j in state['collection']:
                status=subprocess.check_output(['sacct','-n','-X','-j',j+'_'+str(i),'--format=State','--parsable2'],text=True);assert not any(x in status for x in ['FAILED','OUT_OF_MEMORY']),(j,i,status)
            missing.append(i)
        if missing:
            j=submit(str(HERE/'frontier/collect.sbatch'),missing)
            if j:state['collection'].append(j)
        state['complete']={f:count(f) for f in FAMILIES};route_own(state['collection']);atomic(path,state);time.sleep(20)
    from systems.b278_pointwise_source_choice.report import report
    report();state['complete']={f:count(f) for f in FAMILIES};state['phase']='64FIT_pointwise_diagnostic_complete';atomic(path,state)

if __name__=='__main__':main()
