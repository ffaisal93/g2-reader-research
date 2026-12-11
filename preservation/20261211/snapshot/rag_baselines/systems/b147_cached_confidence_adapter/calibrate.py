"""Fixed P(A) confidence score; zero-observed-error calibration, no eval tuning."""
import hashlib,json,time
import joblib,numpy as np
from systems.b139_shared_prefix_controller.run import ROOT,EXP,atomic
from systems.b146_cached_confidence_probe.learn import safe_margin
from systems.b147_cached_confidence_adapter.train import HERE,OLD,SOURCE
from systems.b147_cached_confidence_adapter.head import AcceptanceProbability
from systems.b147_cached_confidence_adapter.prompt import BRIEF
MODES=['direct','brief','text','reference_prefix']

def main():
    if (HERE/'frozen/READY.json').exists():raise RuntimeError('Already calibrated; refusing overwrite')
    rows=[r for r in map(json.loads,SOURCE.read_text().splitlines()) if r['cascade_split']=='calibration'];assert len(rows)==86
    fullmap=json.loads((ROOT/'experiments/b144_primary_aligned_controller/primary/MAP.json').read_text());out={}
    for family in ['q3','q35','gemma4_e4b']:
        reference=json.loads((EXP/'frozen/READY.json').read_text())['models'][family]['selected'];fullcost=[];solvercost=[];nonprefixcost=[];fullquality=[]
        for r in rows:
            stem=hashlib.sha256(r['id'].encode()).hexdigest();old=json.loads((ROOT/'experiments/b140_broad_coverage_controller/evaluation'/family/'records'/(stem+'.json')).read_text());trace=old['trace'];fullcost.append(sum(v['generation_gpu_seconds'] for v in trace));solvercost.append(sum(v['generation_gpu_seconds'] for v in trace if v['stage']=='solve'));nonprefixcost.append(sum(v['generation_gpu_seconds'] for v in trace if v['stage']!='prefix'))
            uid=fullmap[family][r['id']]['full'];j=json.loads((ROOT/'experiments/b144_primary_aligned_controller/primary/judgments'/('anonymous__'+uid+'.json')).read_text())['judge'];fullquality.append([int(j[k]) for k in ['correct','factually_correct','complete']])
        fullcost=np.asarray(fullcost);solvercost=np.asarray(solvercost);nonprefixcost=np.asarray(nonprefixcost);fullquality=np.asarray(fullquality);alternatives=[];heads={}
        for mode in MODES:
            records=[json.loads((HERE/'development'/family/mode/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows]
            for v in records:
                if v['primary_grade'] is None:
                    path=HERE/'extra_primary/judgments'/('anonymous__'+v['primary_uid']+'.json')
                    if path.exists():v['primary_grade']=json.loads(path.read_text())['judge']
            assert all(v['primary_grade'] is not None for v in records),'Unseen exact base answers need offline grading before calibration'
            quality=np.array([[int(v['primary_grade'][k]) for k in ['correct','factually_correct','complete']] for v in records]);y=quality.min(1)
            eligible=np.array([bool(v['answer'].strip()) and not v['generation'].get('probe_skipped') for v in records]);score=np.array([v['generation'].get('probe_probability_A_given_AB',0)*v['generation'].get('probe_AB_probability_mass',0) for v in records]);margin=safe_margin(score,y<1,eligible);accept=eligible&(score>=margin)
            assert not (accept&(y<1)).any()
            cost=np.array([v['generation']['generation_gpu_seconds']+v['generation']['probe_gpu_seconds'] for v in records]);probe=np.array([v['generation']['probe_gpu_seconds'] for v in records])
            newcost=fullcost+probe-accept*solvercost if mode=='reference_prefix' else cost+(~accept)*fullcost
            saving=float(100*(1-newcost.sum()/fullcost.sum()))
            optimistic_cost=fullcost+probe-accept*nonprefixcost if mode=='reference_prefix' else newcost
            optimistic_saving=float(100*(1-optimistic_cost.sum()/fullcost.sum()))
            point={'prefix':mode,'calibration_accepted':int(accept.sum()),'calibration_total':86,'observed_accepted_errors':0,'margin':float(margin) if np.isfinite(margin) else str(margin),'gpu_saving_forecast_percent':saving,'calibration_delta_strict_factual_complete_pp':(100*((quality-fullquality)*accept[:,None]).mean(0)).tolist(),'score':'Full-vocabulary probability mass on A token variants, fixed before calibration','calibration_brier':float(np.mean((score-y)**2)),'base_answer_identity_matches':sum(v['base_answer_matches_stored'] for v in records),'calibration_quality_is_not_population_guarantee':True}
            point.update(optimistic_nonprefix_saving_forecast_percent=optimistic_saving,native_timing_warranted=bool(accept.any() and optimistic_saving>=5),forecast_caveat='Solver-only forecast omits possible cancellation savings; optimistic nonprefix bound includes already-running work and is only an admission screen, never realized savings.')
            head={'family':family,'prefix':mode,'model':AcceptanceProbability(),'columns':np.arange(2),'margin':margin,'enabled':bool(accept.any() and saving>=5),'profile':reference['profile'],'reference_prefix':reference['prefix'],'selection':point,'adapter_path':str(HERE/'checkpoints'/family/'adapter')}
            head['policy_prefixes']=MODES
            if mode=='brief':head.update(reader_kind='direct',draft_system=BRIEF,draft_cap=128,reject_at_cap=True,abstention_marker='UNCERTAIN')
            path=HERE/'frozen'/family;path.mkdir(parents=True,exist_ok=True);joblib.dump(head,path/(mode+'.joblib'));atomic(path/(mode+'_SELECTION.json'),point);heads[mode]=head;alternatives.append(point)
        chosen=max(alternatives,key=lambda v:v['gpu_saving_forecast_percent']);joblib.dump(heads[chosen['prefix']],HERE/'frozen'/family/'selected.joblib');out[family]={'selected':chosen,'enabled':heads[chosen['prefix']]['enabled'],'alternatives':alternatives};print(json.dumps({'family':family,**out[family]}),flush=True)
    atomic(HERE/'frozen/READY.json',{'models':out,'all_models_validation_promising':all(v['enabled'] for v in out.values()),'all_models_native_measurement_warranted':all(any(p['native_timing_warranted'] for p in v['alternatives']) for v in out.values()),'fit':384,'calibration':86,'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'score_choice_used_calibration_labels':False,'evaluation_records_used':False,'frozen_unix':time.time(),'scope':'Forecast only; matched native timing required before confirmation'})
if __name__=='__main__':main()
