"""Finish the small frozen-feature probe, then fit CPU-only readouts."""
import hashlib,json,subprocess,time
from systems.b280_antisymmetric_source_probe.collect import HERE,DATA
from systems.b276_unanchored_cached_choice.run import FAMILIES
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b159_native_refinement_value.workflow import queue,submit
from systems.b152_repair_coverage.workflow import route_own

def main():
    path=HERE/'STATE.json';state=json.loads(path.read_text());rows={f:read(DATA/'data'/(f+'.jsonl')) for f in FAMILIES}
    def count(f):return sum((HERE/'features'/f/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in rows[f])
    while not all(count(f)==len(rows[f]) for f in FAMILIES):
        active={r[0] for r in queue()};missing=[]
        for i,f in enumerate(FAMILIES):
            if count(f)==len(rows[f]) or any(j+'_'+str(i) in active for j in state['collection']):continue
            for j in state['collection']:
                status=subprocess.check_output(['sacct','-n','-X','-j',j+'_'+str(i),'--format=State','--parsable2'],text=True);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),(j,i,status)
            missing.append(i)
        if missing:
            j=submit(str(HERE/'frontier/collect.sbatch'),missing)
            if j:state['collection'].append(j)
        route_own(state['collection']);state['complete']={f:count(f) for f in FAMILIES};atomic(path,state);time.sleep(20)
    from systems.b280_antisymmetric_source_probe.learn import main as learn
    learn();state['complete']={f:count(f) for f in FAMILIES};state['phase']='source_connected_probe_check_complete';atomic(path,state)

if __name__=='__main__':main()
