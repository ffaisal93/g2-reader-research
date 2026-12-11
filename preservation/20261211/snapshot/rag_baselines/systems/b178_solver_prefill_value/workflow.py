"""Cheap prefill collection and source-heldout development probe screen."""
import fcntl,json,time
from systems.b178_solver_prefill_value.data import HERE
from systems.b156_native_source_clean_policy.native import atomic
from systems.b159_native_refinement_value.workflow import submit,queue
from systems.b158_native_continuation_value.workflow import run
from systems.b152_repair_coverage.workflow import route_own


def main():
    guard=(HERE/'coordinator.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    families=['q3','q35','gemma4_e4b']
    while True:
        s=json.loads((HERE/'JOBS.json').read_text());q=queue();counts={}
        for family in families:
            counts[family]={split:len(list((HERE/'states'/split/family).glob('*.json'))) for split in ['fit','calibration']}
            if counts[family]==dict(fit=512,calibration=128) and not (HERE/('PARTIAL_SCREEN_'+family+'.json')).exists():
                from systems.b178_solver_prefill_value.train import main as train
                train([family])
        complete=all(v==dict(fit=512,calibration=128) for v in counts.values())
        atomic(HERE/'STATE.json',dict(phase='FIT_group_CV_and_development_screen' if complete else 'solver_prefill_state_collection',
            counts=counts,confirmation_used=False,quality_cost_success=False))
        if complete:
            models={}
            for family in families:models.update(json.loads((HERE/('PARTIAL_SCREEN_'+family+'.json')).read_text())['models'])
            atomic(HERE/'DEVELOPMENT_SCREEN.json',dict(models=models,
                all_model_screen_promising=all(v['accepted']>0 and v['net_gpu_forecast_percent']>=5 for v in models.values()),
                confirmation_used=False,quality_cost_success_demonstrated=False));return
        active=any(any(v[0].startswith(j+'_') for j in s['collection']) for v in q)
        if not active:
            for j in s['collection']:
                states=run(['sacct','-n','-X','-j',j,'--format=State','--parsable2'])
                assert not any(v in states for v in ['FAILED','OUT_OF_MEMORY']),states
            tasks=[i for i,f in enumerate(families) if counts[f]!=dict(fit=512,calibration=128)]
            j=submit(str(HERE/'frontier/run.sbatch'),tasks)
            if j:s['collection'].append(j);atomic(HERE/'JOBS.json',s)
        route_own(s['collection']);time.sleep(20)


if __name__=='__main__':main()
