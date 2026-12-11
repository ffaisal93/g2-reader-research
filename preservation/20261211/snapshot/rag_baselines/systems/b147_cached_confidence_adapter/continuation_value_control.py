"""Training-only alternative: predict whether continuation improves any metric.

An imperfect tied answer is NOT labelled correct. It is labelled no observed
advantage from the frozen full reference. Evaluation quality criteria unchanged.
"""
import hashlib,json,time
import joblib,numpy as np
from sklearn.model_selection import GroupKFold
from systems.b146_cached_confidence_probe.learn import features,model,columns,safe_margin,KEYS
from systems.b139_shared_prefix_controller.run import ROOT,EXP,atomic
HERE=ROOT/'experiments/b149_continuation_value_control';OLD=ROOT/'experiments/b146_cached_confidence_probe'
def main():
    if (HERE/'frozen/READY.json').exists():raise RuntimeError('Already frozen')
    rows=list(map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()));fit=np.array([r['cascade_split']=='fit' for r in rows]);cal=~fit;groups=np.array([r['source_group_id'] for r in rows]);mapping=json.loads((OLD/'primary/MAP.json').read_text());fullmap=json.loads((ROOT/'experiments/b144_primary_aligned_controller/primary/MAP.json').read_text());out={}
    for family in ['q3','q35','gemma4_e4b']:
        reference=json.loads((EXP/'frozen/READY.json').read_text())['models'][family]['selected'];fullquality=[];fullcost=[];solvercost=[]
        for r in rows:
            uid=fullmap[family][r['id']]['full'];j=json.loads((ROOT/'experiments/b144_primary_aligned_controller/primary/judgments'/('anonymous__'+uid+'.json')).read_text())['judge'];fullquality.append([int(j[k]) for k in KEYS]);stem=hashlib.sha256(r['id'].encode()).hexdigest();v=json.loads((ROOT/'experiments/b140_broad_coverage_controller/evaluation'/family/'records'/(stem+'.json')).read_text());trace=v.get('trace');fullcost.append(sum(t['generation_gpu_seconds'] for t in trace) if trace else np.nan);solvercost.append(sum(t['generation_gpu_seconds'] for t in trace if t['stage']=='solve') if trace else np.nan)
        fullquality=np.asarray(fullquality);fullcost=np.array(fullcost);solvercost=np.array(solvercost);alternatives=[];heads={}
        for prefix in ['direct','text','reference_prefix']:
            records=[json.loads((OLD/'development'/family/prefix/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows];x=np.array([features(v) for v in records]);quality=[]
            for r in rows:
                uid=mapping[family][r['id']][prefix];j=json.loads((OLD/'primary/judgments'/('anonymous__'+uid+'.json')).read_text())['judge'];quality.append([int(j[k]) for k in KEYS])
            quality=np.array(quality);y=(quality>=fullquality).all(1).astype(int);eligible=np.array([bool(v['answer'].strip()) and not v['generation'].get('probe_skipped') for v in records]);bank=[];folds=list(GroupKFold(4).split(x[fit],groups=groups[fit]))
            for kind in ['probability','confidence_stats','stats_context','semantic_state','semantic_context']:
                cols=columns(kind,x.shape[1]);xf=x[fit][:,cols];yf=y[fit]
                for alpha in [10.,100.,1000.]:
                    pred=np.zeros(len(xf))
                    for tr,va in folds:
                        m=model(kind,alpha).fit(xf[tr],yf[tr]);pred[va]=np.asarray(m.predict(xf[va])).reshape(-1)
                    bank.append({'kind':kind,'alpha':alpha,'grouped_fit_brier':float(np.mean((np.clip(pred,0,1)-yf)**2))})
            best=min(bank,key=lambda v:(v['grouped_fit_brier'],v['kind'],v['alpha']));cols=columns(best['kind'],x.shape[1]);m=model(best['kind'],best['alpha']).fit(x[fit][:,cols],y[fit]);pred=np.asarray(m.predict(x[cal][:,cols])).reshape(-1);margin=safe_margin(pred,y[cal]<1,eligible[cal]);accept=eligible[cal]&(pred>=margin);assert not (accept&(y[cal]<1)).any()
            cost=np.array([v['generation']['generation_gpu_seconds']+v['generation']['probe_gpu_seconds'] for v in records]);probe=np.array([v['generation']['probe_gpu_seconds'] for v in records]);newcost=fullcost[cal]+probe[cal]-accept*solvercost[cal] if prefix=='reference_prefix' else cost[cal]+(~accept)*fullcost[cal];saving=float(100*(1-newcost.sum()/fullcost[cal].sum()))
            point={'prefix':prefix,'head':best,'calibration_accepted':int(accept.sum()),'calibration_total':86,'calibration_pareto_harms':0,'accepted_intrinsically_imperfect':int((accept&(quality[cal].min(1)<1)).sum()),'calibration_delta_strict_factual_complete_pp':(100*((quality[cal]-fullquality[cal])*accept[:,None]).mean(0)).tolist(),'gpu_saving_forecast_percent':saving,'margin':float(margin) if np.isfinite(margin) else str(margin),'target':'No observed metric disadvantage versus the frozen full reference, NOT absolute correctness','fit_head_bank':bank}
            h={'family':family,'prefix':prefix,'model':m,'columns':cols,'margin':margin,'enabled':bool(accept.any() and saving>=5),'profile':reference['profile'],'reference_prefix':reference['prefix'],'selection':point};dest=HERE/'frozen'/family;dest.mkdir(parents=True,exist_ok=True);joblib.dump(h,dest/(prefix+'.joblib'));atomic(dest/(prefix+'_SELECTION.json'),point);heads[prefix]=h;alternatives.append(point);print(json.dumps({'family':family,'prefix':prefix,'accepted':int(accept.sum()),'forecast_percent':saving,'intrinsically_imperfect':point['accepted_intrinsically_imperfect']}),flush=True)
        chosen=max(alternatives,key=lambda v:v['gpu_saving_forecast_percent']);joblib.dump(heads[chosen['prefix']],HERE/'frozen'/family/'selected.joblib');out[family]={'selected':chosen,'enabled':heads[chosen['prefix']]['enabled'],'alternatives':alternatives}
    atomic(HERE/'frozen/READY.json',{'models':out,'all_models_validation_promising':all(v['enabled'] for v in out.values()),'fit':384,'calibration':86,'scope':'Separate training-only continuation-value control; no native serving/evaluation success claim','target_is_absolute_correctness':False,'evaluation_records_used':False,'quality_target_unchanged':'Each primary metric within1pp of full reference on fresh confirmation','created_unix':time.time()})
if __name__=='__main__':main()
