"""CPU-only selection-objective control on frozen B146 states; never eval data.

Choose a head by source-grouped FIT zero-error coverage, then independently
calibrate its threshold. This is a separate candidate, not B147 LoRA training.
"""
import hashlib,json,time
import joblib,numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from systems.b146_cached_confidence_probe.learn import features,safe_margin,columns,HERE as OLD
from systems.b139_shared_prefix_controller.run import ROOT,atomic
HERE=ROOT/'experiments/b148_tail_objective_control'
def estimator(kind,parameter):
    if kind=='logistic':return make_pipeline(StandardScaler(),LogisticRegression(C=parameter,max_iter=1000,random_state=148))
    if kind=='ridge':return make_pipeline(StandardScaler(),Ridge(alpha=parameter))
    return HistGradientBoostingClassifier(max_iter=100,max_depth=2,min_samples_leaf=20,learning_rate=.05,l2_regularization=parameter,random_state=148)
def predict(model,x):return model.predict_proba(x)[:,1] if hasattr(model,'predict_proba') else model.predict(x)
def main():
    rows=list(map(json.loads,(ROOT/'experiments/b143_clean_adaptive_controller/CLEAN_GENERATION.jsonl').read_text().splitlines()));fit=np.array([r['cascade_split']=='fit' for r in rows]);cal=~fit;groups=np.array([r['source_group_id'] for r in rows]);mapping=json.loads((OLD/'primary/MAP.json').read_text());out={}
    for family in ['q3','q35','gemma4_e4b']:
        out[family]={}
        for mode in ['direct','text','reference_prefix']:
            records=[json.loads((OLD/'development'/family/mode/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json')).read_text()) for r in rows];x=np.array([features(v) for v in records]);y=[]
            for r in rows:
                uid=mapping[family][r['id']][mode];j=json.loads((OLD/'primary/judgments'/('anonymous__'+uid+'.json')).read_text())['judge'];y.append(int(all(j[k] for k in ['correct','factually_correct','complete'])))
            y=np.array(y);eligible=np.array([bool(v['answer'].strip()) and not v['generation'].get('probe_skipped') for v in records]);bank=[];models={}
            for kind,values in [('logistic',[.01,.1,1.]),('ridge',[10.,100.,1000.]),('hist',[1.,10.])]:
                for subset in (['stats_context'] if kind=='hist' else ['stats_context','semantic_context']):
                    cols=columns(subset,x.shape[1]);xf=x[fit][:,cols];yf=y[fit]
                    for parameter in values:
                        pred=np.zeros(len(xf))
                        for tr,va in GroupKFold(4).split(xf,groups=groups[fit]):
                            m=estimator(kind,parameter).fit(xf[tr],yf[tr]);pred[va]=predict(m,xf[va])
                        margin=safe_margin(pred,yf<1,eligible[fit]);accept=eligible[fit]&(pred>=margin);brier=float(np.mean((np.clip(pred,0,1)-yf)**2));name=f'{kind}_{subset}_{parameter}';bank.append({'name':name,'kind':kind,'subset':subset,'parameter':parameter,'grouped_fit_zero_error_accepts':int(accept.sum()),'grouped_fit_brier':brier});models[name]=cols
            best=min(bank,key=lambda v:(-v['grouped_fit_zero_error_accepts'],v['grouped_fit_brier'],v['name']));cols=models[best['name']];model=estimator(best['kind'],best['parameter']).fit(x[fit][:,cols],y[fit]);pred=predict(model,x[cal][:,cols]);margin=safe_margin(pred,y[cal]<1,eligible[cal]);accept=eligible[cal]&(pred>=margin)
            assert not (accept&(y[cal]<1)).any()
            point={'selected_by_fit_only':best,'calibration_accepted':int(accept.sum()),'calibration_total':86,'calibration_errors':0,'calibration_brier':float(np.mean((np.clip(pred,0,1)-y[cal])**2)),'fit_head_bank':bank,'evaluation_records_used':False};dest=HERE/family;dest.mkdir(parents=True,exist_ok=True);atomic(dest/(mode+'.json'),point);joblib.dump({'model':model,'columns':cols,'margin':margin},dest/(mode+'.joblib'));out[family][mode]=point;print(json.dumps({'family':family,'mode':mode,'accepted':int(accept.sum()),'best':best}),flush=True)
    atomic(HERE/'RESULTS.json',{'models':out,'fit':384,'calibration':86,'scope':'CPU fit/calibration control only; no serving or evaluation success claim','created_unix':time.time()})
if __name__=='__main__':main()
