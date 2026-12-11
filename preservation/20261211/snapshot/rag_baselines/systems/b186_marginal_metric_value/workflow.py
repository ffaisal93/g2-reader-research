"""Require mechanics, then measure all CAL questions within the global20-job cap."""
import fcntl,hashlib,json,time
from systems.b178_solver_prefill_value.data import ROOT,SOURCE
from systems.b156_native_source_clean_policy.native import atomic,read
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b158_native_continuation_value.workflow import run
from systems.b152_repair_coverage.workflow import route_own
HERE=ROOT/'experiments/b186_marginal_metric_value'

def main():
    lock=(HERE/'measurement_coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        smoke=[json.loads(p.read_text()) for p in (HERE/'integrated_smoke/q35').glob('*.json')]
        if len(smoke)==8:break
        time.sleep(20)
    assert all(all(r['checks'].values()) for r in smoke)
    ratio=lambda field:100*(1-sum(r['modes']['adaptive'][field] for r in smoke)/sum(r['modes']['always_reference'][field] for r in smoke))
    gpu=ratio('gpu_seconds');lat=ratio('response_seconds');atomic(HERE/'INTEGRATED_SMOKE_REPORT.json',dict(cases=8,all_parity_checks_pass=True,actual_gpu_saving_percent=gpu,actual_latency_saving_percent=lat,selected_mechanical_panel_only=True,quality_cost_success=False))
    if gpu<=0:raise RuntimeError('Smoke cost futility; inspect before full measurement')
    rows=sorted(read(SOURCE/'splits/calibration/generation.jsonl'),key=lambda r:hashlib.sha256(('serve178'+r['id']).encode()).hexdigest());ids={i:{r['id'] for j in range(4) for r in rows[(4*i+j)::32]} for i in range(8)}
    statepath=HERE/'MEASUREMENT_JOBS.json';state=json.loads(statepath.read_text()) if statepath.exists() else dict(jobs=[],max_total_jobs=20)
    while True:
        records=[json.loads(p.read_text()) for p in (HERE/'calibration_serving/q35').glob('*.json')];done={r['id'] for r in records};assert all(all(r['checks'].values()) for r in records)
        q=queue();owned=[v for v in q if any(v[0].startswith(j+'_') for j in state['jobs'])]
        if len(done)==128 and not owned:
            from systems.b186_marginal_metric_value.report import main as report
            report();return
        active={int(v[0].rsplit('_',1)[1]) for v in owned}
        missing=[i for i in range(8) if not ids[i]<=done and i not in active]
        room=20-len(q)
        if missing and room>0:
            for j in state['jobs']:
                status=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2'])
                assert not any(v in status for v in ['FAILED','OUT_OF_MEMORY']),status
            j=submit(str(HERE/'frontier/measure.sbatch'),missing[:room])
            if j:state['jobs'].append(j);atomic(statepath,state)
        atomic(HERE/'MEASUREMENT_STATE.json',dict(completed=len(done),expected=128,active_nodes=sorted(active),quality_cost_success=False))
        route_own(state['jobs']);time.sleep(25)
if __name__=='__main__':main()
