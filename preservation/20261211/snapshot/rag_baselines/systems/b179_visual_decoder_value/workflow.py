"""Bounded parallel collection, exact parity guard, then FIT-only head selection."""
import fcntl,json,shutil,time
from systems.b179_visual_decoder_value.collect import HERE
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b158_native_continuation_value.workflow import run
from systems.b152_repair_coverage.workflow import route_own
from systems.b156_native_source_clean_policy.native import atomic

FAMILIES=['q3','q35','gemma4_e4b']


def main():
    lock=(HERE/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        state=json.loads((HERE/'JOBS.json').read_text());q=queue()
        active=[v for v in q if any(v[0].startswith(j+'_') for j in state['collection'])]
        failures=list((HERE/'parity_failures').glob('*/*.json'))
        if failures:
            for v in active:run(['scancel',v[0]])
            atomic(HERE/'STATE.json',dict(phase='stopped_for_raw_prefix_parity_investigation',failures=[str(p) for p in failures],confirmation_used=False))
            raise RuntimeError('Raw prefix changed; cached labels cannot be reused without investigation.')
        counts={f:{split:len(list((HERE/'states'/split/f).glob('*.json'))) for split in ['fit','calibration']} for f in FAMILIES}
        done={f:v==dict(fit=512,calibration=128) for f,v in counts.items()}
        for v in active:
            if v[2]=='PENDING' and done[FAMILIES[int(v[0].rsplit('_',1)[1])%3]]:run(['scancel',v[0]])
        for family in FAMILIES:
            if done[family] and not (HERE/('PARTIAL_SCREEN_'+family+'.json')).exists():
                from systems.b179_visual_decoder_value.train import main as train
                train([family])
        atomic(HERE/'STATE.json',dict(phase='actual_visual_state_collection_and_FIT_group_CV',counts=counts,
            raw_prefix_mismatches=0,confirmation_used=False,quality_cost_success=False))
        if all(done.values()):
            models={}
            for family in FAMILIES:models.update(json.loads((HERE/('PARTIAL_SCREEN_'+family+'.json')).read_text())['models'])
            atomic(HERE/'DEVELOPMENT_SCREEN.json',dict(models=models,confirmation_used=False,quality_cost_success_demonstrated=False,
                all_model_screen_promising=all(v['estimated_unstarted_work_gpu_reduction_percent']>=5 for v in models.values())))
            return
        if not active:
            for j in state['collection']:
                states=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2'])
                assert not any(v in states for v in ['FAILED','OUT_OF_MEMORY']),states
            # No collector can still own a claim at this point.
            if (HERE/'claims').exists():shutil.rmtree(HERE/'claims')
            tasks=[i for i in range(18) if not done[FAMILIES[i%3]]]
            tasks=tasks[:max(0,19-len(queue()))]
            j=submit(str(HERE/'frontier/run.sbatch'),tasks) if tasks else None
            if j:state['collection'].append(j);atomic(HERE/'JOBS.json',state)
        # Prefer the integrated timing smoke when a short develop slot opens.
        smoke=HERE.parent/'b178_solver_prefill_value/INTEGRATED_SMOKE_JOB.json'
        if smoke.exists():
            job=json.loads(smoke.read_text()).get('job')
            if job:route_own([job])
        route_own(state['collection']);time.sleep(20)


if __name__=='__main__':main()
