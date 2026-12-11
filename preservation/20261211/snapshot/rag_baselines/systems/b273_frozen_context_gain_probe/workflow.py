"""Parallel frozen-feature collection; fit/calibrate on CPU after completion."""
import hashlib, json, runpy, subprocess, time
from systems.b273_frozen_context_gain_probe.collect import HERE, DATA
from systems.b156_native_source_clean_policy.native import read, atomic
from systems.b159_native_refinement_value.workflow import queue, submit
from systems.b152_repair_coverage.workflow import route_own

def main():
    path=HERE/'STATE.json';state=json.loads(path.read_text()) if path.exists() else dict(collection=[],phase='frozen_feature_collection');rows={f:read(DATA/'data'/(f+'.jsonl')) for f in ['q3','q35']}
    def done(task):
        family=['q3','q35'][task//8];node=task%8;chosen=[r for i,r in enumerate(rows[family]) if i%64 in range(node*8,node*8+8)]
        return all((HERE/'features'/r['split']/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).exists() for r in chosen)
    while not all(done(t) for t in range(16)):
        active={v[0] for v in queue()};missing=[]
        for task in range(16):
            if done(task) or any(j+'_'+str(task) in active for j in state['collection']):continue
            for job in state['collection']:
                status=subprocess.check_output(['sacct','-n','-X','-j',job+'_'+str(task),'--format=State','--parsable2'],text=True);assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),(job,task,status)
            missing.append(task)
        if missing and len(active)<20:
            job=submit(str(HERE/'frontier/collect.sbatch'),missing[:20-len(active)])
            if job:state['collection'].append(job)
        route_own(state['collection']);atomic(path,state);time.sleep(20)
    runpy.run_module('systems.b273_frozen_context_gain_probe.learn',run_name='__main__');runpy.run_module('systems.b273_frozen_context_gain_probe.report',run_name='__main__');state['phase']='frozen_context_probe_development_replay_complete_no_serving_or_fresh_success_claim';atomic(path,state)

if __name__=='__main__':main()
