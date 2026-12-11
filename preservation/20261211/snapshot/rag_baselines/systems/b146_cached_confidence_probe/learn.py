"""Learn an intrinsic stop/continue decision, selecting heads before calibration."""
import hashlib,json,time
import joblib,numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from scipy.stats import beta
from systems.b139_shared_prefix_controller.run import ROOT,atomic
from systems.b138_state_aware_cascade.signals import pack
HERE=ROOT/'experiments/b146_cached_confidence_probe'
KEYS=['correct','factually_correct','complete']
def features(record):
    path=HERE/'development'/record['family']/record['prefix']/(hashlib.sha256(record['id'].encode()).hexdigest()+'.npz')
    a=np.load(path);h=np.asarray(a['hidden'],dtype=float);h=h/max(np.linalg.norm(h),1e-8)
    aux=pack(np.zeros(25),h,record['question'],record['answer'],record['source_chunks'])[25:38]
    return np.r_[a['features'],aux,h]
def model(kind,alpha):return make_pipeline(StandardScaler(),Ridge(alpha=alpha))
def columns(kind,n):
    if kind=='probability':return np.array([0])
    if kind=='confidence_stats':return np.arange(7)
    if kind=='stats_context':return np.arange(20)
    if kind=='semantic_state':return np.arange(20,n)
    if kind=='semantic_context':return np.arange(n)
    raise ValueError(kind)
def safe_margin(pred,bad,eligible):
    if not eligible.any():return np.inf
    if not (eligible&bad).any():return float(pred[eligible].min())
    worst=float(pred[eligible&bad].max());above=pred[eligible&(pred>worst)]
    # Same zero-error calibration admissions, with a numerical gap rather
    # than a one-ULP cutoff vulnerable to tiny serving roundoff differences.
    return float((worst+above.min())/2) if len(above) else np.inf
def main():
    if (HERE/'frozen/READY.json').exists():raise RuntimeError('Already frozen; do not overwrite')
    rows=list(map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()));fit=np.array([r['cascade_split']=='fit' for r in rows]);cal=~fit;groups=np.array([r['source_group_id'] for r in rows]);mapping=json.loads((HERE/'primary/MAP.json').read_text());fullmap=json.loads((ROOT/'experiments/b144_primary_aligned_controller/primary/MAP.json').read_text());out={}
    for family in ['q3','q35','gemma4_e4b']:
        alternatives=[];frozen={}
        reference=json.loads((ROOT/'experiments/b139_shared_prefix_controller/frozen/READY.json').read_text())['models'][family]['selected'];fullcost=[];fullquality=[];branch_savings=[]
        for r in rows:
            stem=hashlib.sha256(r['id'].encode()).hexdigest();old=json.loads((ROOT/'experiments/b140_broad_coverage_controller/evaluation'/family/'records'/(stem+'.json')).read_text());trace=old.get('trace')
            if trace is None:
                assert r['cascade_split']=='fit','Calibration timing must be native, not imputed'
                fullcost.append(np.nan);branch_savings.append(np.nan)
            else:
                fullcost.append(sum(t['generation_gpu_seconds'] for t in trace));branch_savings.append(sum(t['generation_gpu_seconds'] for t in trace if t['stage']=='solve'))
            uid=fullmap[family][r['id']]['full'];j=json.loads((ROOT/'experiments/b144_primary_aligned_controller/primary/judgments'/('anonymous__'+uid+'.json')).read_text())['judge'];fullquality.append([float(j[k]) for k in KEYS])
        fullcost=np.asarray(fullcost);fullquality=np.asarray(fullquality)
        assert np.isfinite(fullcost[cal]).all() and (fullcost[cal]>0).all()
        for prefix in ['direct','text','reference_prefix']:
            records=[json.loads((HERE/'development'/family/prefix/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows];x=np.asarray([features(v) for v in records]);quality=[]
            for r in rows:
                uid=mapping[family][r['id']][prefix];j=json.loads((HERE/'primary/judgments'/('anonymous__'+uid+'.json')).read_text())['judge'];quality.append([float(j[k]) for k in KEYS])
            quality=np.asarray(quality);y=quality.min(1);eligible=np.array([bool(v['answer'].strip()) and not v['generation'].get('probe_skipped') for v in records]);cost=np.array([v['generation']['generation_gpu_seconds']+v['generation']['probe_gpu_seconds'] for v in records]);folds=list(GroupKFold(4).split(x[fit],groups=groups[fit]));bank=[]
            # Head form/regularization chosen by source-grouped FIT folds only.
            for kind in ['probability','confidence_stats','stats_context','semantic_state','semantic_context']:
                cols=columns(kind,x.shape[1]);xf=x[fit][:,cols];yf=y[fit]
                for alpha in [10.,100.,1000.]:
                    scores=np.zeros(len(xf))
                    for tr,va in folds:
                        m=model(kind,alpha).fit(xf[tr],yf[tr]);scores[va]=np.asarray(m.predict(xf[va])).reshape(-1)
                    bank.append({'kind':kind,'alpha':alpha,'grouped_fit_brier':float(np.mean((np.clip(scores,0,1)-yf)**2))})
            best=min(bank,key=lambda v:(v['grouped_fit_brier'],v['kind'],v['alpha']));cols=columns(best['kind'],x.shape[1]);m=model(best['kind'],best['alpha']).fit(x[fit][:,cols],y[fit]);pred=np.asarray(m.predict(x[cal][:,cols])).reshape(-1);margin=safe_margin(pred,y[cal]<1,eligible[cal]);accept=eligible[cal]&(pred>=margin);assert not (accept&(y[cal]<1)).any()
            # Prefix is paid on every request; full reference paid on rejection.
            newcost=cost[cal]+(~accept)*fullcost[cal]
            if prefix=='reference_prefix':
                # Solver-only forecast: LOCATE/GROUND can already be running
                # alongside the draft. Actual cancellation savings must be timed.
                probe=np.array([v['generation']['probe_gpu_seconds'] for v in records]);newcost=fullcost[cal]+probe[cal]-accept*np.asarray(branch_savings)[cal]
            saving=100*(1-newcost.sum()/fullcost[cal].sum());n=int(accept.sum());upper=float(beta.ppf(.95,1,n)) if n else 1.;point={'prefix':prefix,'head':best,'calibration_accepted':n,'calibration_total':int(cal.sum()),'observed_accepted_errors':0,'one_sided95_error_upper_bound':upper,'gpu_saving_forecast_percent':float(saving),'calibration_delta_strict_factual_complete_pp':(100*((quality[cal]-fullquality[cal])*accept[:,None]).mean(0)).tolist(),'prefix_probe_mean_gpu_seconds':float(cost[cal].mean()),'full_reference_mean_gpu_seconds':float(fullcost[cal].mean()),'margin':margin if np.isfinite(margin) else str(margin),'head_selection_used_calibration_labels':False,'scheduling':'reuse original parallel prefix; cancel downstream work' if prefix=='reference_prefix' else 'cheap sequential prefix, unchanged full reference on rejection'}
            head={'family':family,'prefix':prefix,'model':m,'columns':cols,'margin':margin,'enabled':bool(n and saving>=5),'features':'quoted-candidate cached state + 7 stats + 13 source support','profile':reference['profile'],'reference_prefix':reference['prefix'],'selection':point};frozen[prefix]=head;alternatives.append(point);dest=HERE/'frozen'/family;dest.mkdir(parents=True,exist_ok=True);joblib.dump(head,dest/(prefix+'.joblib'));atomic(dest/(prefix+'_SELECTION.json'),{'fit_only_head_bank':bank,'calibration':point})
        chosen=max(alternatives,key=lambda v:v['gpu_saving_forecast_percent']);head=frozen[chosen['prefix']];joblib.dump(head,HERE/'frozen'/family/'selected.joblib');out[family]={'selected':chosen,'enabled':head['enabled'],'alternatives':alternatives};print(json.dumps({'family':family,**out[family]}),flush=True)
    atomic(HERE/'frozen/READY.json',{'models':out,'all_models_validation_promising':all(v['enabled'] for v in out.values()),'fit':int(fit.sum()),'calibration':int(cal.sum()),'training_source_sha256':hashlib.sha256((ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_bytes()).hexdigest(),'evaluation_records_used':False,'prior_failed_pilots_inspired_design':True,'frozen_unix':time.time(),'quality_scope':'zero observed absolute candidate errors on calibration, not a statistical noninferiority guarantee','cost_scope':'training-trace forecast; requires matched native confirmation including all prefix and CPU costs'})
if __name__=='__main__':main()
