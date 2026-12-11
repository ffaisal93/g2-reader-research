"""Measured development gate, never an automatic fresh-test launch."""
import json,shutil,time
from systems.b164_cheap_first_native.collect import HERE
from systems.b159_native_refinement_value.workflow import queue,run,family
from systems.b164_cheap_first_native.workflow import submit
from systems.b156_native_source_clean_policy.native import atomic
from systems.b152_repair_coverage.workflow import route_own

FAMILIES=['q3','q35','gemma4_e4b']
def states(job):
    values=[v.split('|')[0].strip().split()[0].rstrip('+') for v in run(['sacct','-n','-X','-j',str(job),'--format=State','--parsable2']).splitlines() if v.strip()]
    assert values,('No accounting for submitted job',job)
    assert not any(v in ['FAILED','OUT_OF_MEMORY'] for v in values),('Inspect application failure; no blind retry',job,values)
    return values

def main():
    path=HERE/'MEASUREMENT_STATE.json';state=json.loads(path.read_text()) if path.exists() else dict(attempts=[])
    screen=json.loads((HERE/'DEVELOPMENT_SCREEN.json').read_text())['models']
    no_exit=[f for f,v in screen.items() if not v['accepted'] or v['estimated_gpu_reduction_percent']<=0]
    if no_exit:
        atomic(path,dict(state,phase='no_exit_for_some_models_review_before_full_measurement',models_without_exits=no_exit,
            fresh_confirmation_used=False,success_demonstrated=False,
            reason='At least one family has no safe exit or a nonpositive preliminary cost screen. Inspect coverage before a full measurement matrix. Forecasts are not actual savings.'))
        return
    while True:
        q=queue();counts={f:len(list((HERE/'calibration_serving/timing'/f).glob('*.json'))) for f in FAMILIES}
        complete={f:n==128 for f,n in counts.items()};state['counts']=counts
        if not all(complete.values()):
            job=state.get('serve_job');active=[v for v in q if job and v[0].startswith(job+'_')]
            if active:
                conditions=states(job)
                for v in active:
                    if v[2]=='PENDING' and complete[family(int(v[0].rsplit('_',1)[1]))]:run(['scancel',v[0]])
            else:
                if job:
                    state['attempts'].append(dict(job=job,states=states(job)))
                    if (HERE/'serving_claims').exists():shutil.rmtree(HERE/'serving_claims')
                order=[i for k in range(8) for i in ([k] if k<6 else [])+([6+k] if k<6 else [])+[12+k]]
                tasks=[i for i in order if not complete[family(i)]]
                job=submit(str(HERE/'frontier/serve.sbatch'),tasks)
                if job:state['serve_job']=job
            state['phase']='measuring_cheap_first_actual_cost_and_cheap_controls';jobs=[state.get('serve_job')]
        else:
            from systems.b164_cheap_first_native.report import prepare,report
            base=HERE/'calibration_serving'
            if not (base/'canonical/MANIFEST.json').exists():prepare('calibration')
            primary=json.loads((base/'canonical/MANIFEST.json').read_text())
            paired=json.loads((base/'paired/MANIFEST.json').read_text())
            missing_primary=sum(not (base/'canonical/judgments'/('anonymous__'+uid+'.json')).exists() for uid in primary['missing'])
            missing_paired=sum(not (base/'paired/judgments'/(uid+'.json')).exists() for uid in paired['missing'])
            state.update(missing_primary=missing_primary,missing_paired=missing_paired)
            job=state.get('grade_job');active=any(job and v[0].startswith(job+'_') for v in q)
            if not missing_primary and not missing_paired and not active:
                report('calibration');result=json.loads((base/'RESULTS.json').read_text())
                state.update(phase='measured_development_complete_requires_review',all_model_point_targets_met=result['all_model_point_targets_met'],
                    fresh_confirmation_used=False,success_demonstrated=False)
                atomic(path,state);return
            if not active:
                if job:states(job)
                new=submit(str(HERE/'frontier/measure_grade.sbatch'),[0,1])
                if new:state['grade_job']=new
            jobs=[state.get('grade_job')];state['phase']='offline_measured_development_grading'
        atomic(path,state);route_own([j for j in jobs if j]);time.sleep(20)

if __name__=='__main__':main()
