"""Collect the three independent small-model shared-graph experiments."""
import fcntl,json,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'experiments/b341_global_model_suite'
MODELS=['b341_global_qwen3_2b','b342_global_qwen35_2b','b343_global_gemma4_e4b']

def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def step():
    results={};complete=[]
    for name in ['b340_global_content_graph']+MODELS:
        folder=ROOT/'experiments'/name;manifest=json.loads((folder/'MANIFEST.json').read_text())
        final=folder/'FINAL_AUDIT.json';done=final.exists() and json.loads(final.read_text()).get('complete')
        if done:complete.append(name)
        state=json.loads((folder/'STATE.json').read_text())
        result=json.loads((folder/'RESULTS.json').read_text()) if (folder/'RESULTS.json').exists() else {}
        results[name]=dict(model=manifest['model'],phase=state['phase'],complete=bool(done),results=result)
    atomic(HERE/'RESULTS.json',results)
    atomic(HERE/'STATE.json',dict(completed_experiments=complete,expected=4,phase='complete' if len(complete)==4 else 'running_or_waiting',unix=time.time()))
    if len(complete)==4:
        manifests=[json.loads((ROOT/'experiments'/e/'MANIFEST.json').read_text()) for e in MODELS]
        assert len({m['model'] for m in manifests})==3
        assert all(m['graph_attributes_and_links_shared_between_models'] is False for m in manifests)
        assert len({m['source_inventory_sha256'] for m in manifests})==1
        atomic(HERE/'FINAL_AUDIT.json',dict(complete=True,questions=2271,repetitions=1,small_model_experiments=MODELS,
            model_specific_graphs=True,source_inventory_shared_only=True,graphs_per_model=1,unix=time.time()))
        return True
    return False

def main():
    with (HERE/'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not step():time.sleep(30)
if __name__=='__main__':main()
