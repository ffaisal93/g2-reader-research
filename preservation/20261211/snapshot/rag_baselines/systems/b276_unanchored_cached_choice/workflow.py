"""Resume only the frozen small FIT diagnostic; do not launch a benchmark."""
import hashlib, json, subprocess, time
from systems.b156_native_source_clean_policy.native import read, atomic
from systems.b276_unanchored_cached_choice.run import HERE, DATA, FAMILIES
from systems.b159_native_refinement_value.workflow import submit, queue
from systems.b152_repair_coverage.workflow import route_own

def main():
    rows=read(DATA/'INPUTS.jsonl');path=HERE/'STATE.json';state=json.loads(path.read_text())
    def done(f):return all((HERE/'records'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in rows)
    while not all(done(f) for f in FAMILIES):
        active={r[0] for r in queue()};missing=[]
        for i,f in enumerate(FAMILIES):
            if done(f) or any(j+'_'+str(i) in active for j in state['collection']):continue
            for j in state['collection']:
                status=subprocess.check_output(['sacct','-n','-X','-j',j+'_'+str(i),'--format=State','--parsable2'],text=True)
                assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),(j,i,status)
            missing.append(i)
        if missing:
            j=submit(str(HERE/'frontier/collect.sbatch'),missing)
            if j:state['collection'].append(j)
        state['complete']={f:sum((HERE/'records'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in rows) for f in FAMILIES};atomic(path,state);route_own(state['collection']);time.sleep(20)
    from systems.b276_unanchored_cached_choice.report import report
    report();state['phase']='64FIT_diagnostic_complete_no_generalization_or_serving_claim';atomic(path,state)

if __name__=='__main__':main()
