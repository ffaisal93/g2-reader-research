"""Choose confidence or incremental-value heads on development data only."""
import hashlib,json,time
import joblib,numpy as np
from sklearn.model_selection import GroupKFold
from systems.b138_state_aware_cascade.learn import fit_head,predict
from systems.b138_state_aware_cascade.signals import pack
from systems.b140_broad_coverage_controller.learn import safe_threshold,KEYS
from systems.b141_join_controller.learn import notes,fit_late,predict_late
from systems.b141_join_controller.signals import augment
from systems.b139_shared_prefix_controller.run import ROOT,atomic
from systems.b143_clean_adaptive_controller.learn import clean_cv
EXP=ROOT/'experiments/b145_strict_confidence_controller';DATA=ROOT/'experiments/b140_broad_coverage_controller';OLD=ROOT/'experiments/b139_shared_prefix_controller'

def select_head(x,targets,bad,eligible,fit,cal,folds,savings,profile,prefix,family,late):
    kinds=['context_linear','context_pca','state_pca','state_probe','context_tree'] if late else ['uncertainty','uncertainty_context','state_uncertainty_context','state_probe','context_tree']
    points=[];best=None;best_rank=None
    for objective,y in targets.items():
        scale=max(float(np.var(y[fit])),1e-8)
        for kind in kinds:
            for alpha in ([0.] if kind=='context_tree' else [10.,100.,1000.]):
                if late:
                    model=fit_late(x[fit],y[fit],kind,alpha);head={'kind':kind,'model':model,'context_dimension':62,'feature_version':'join_support24_v1'};pred=predict_late(head,x[cal])
                else:
                    model=fit_head(x[fit],y[fit,None],kind,alpha);head={'kind':kind,'model':model};pred=np.asarray(predict(model,x[cal],kind)).reshape(-1)
                margin=safe_threshold(pred,bad[cal],eligible);exit=(pred>=margin)&eligible
                assert not (exit&bad[cal]).any()
                mse=clean_cv(x[fit],y[fit],folds,kind,alpha,late)/scale
                point={'objective':objective,'kind':kind,'alpha':alpha,'margin':margin,'exits':int(exit.sum()),'saved_branch_gpu_seconds':float(savings[exit].sum()),'normalized_cv_mse':mse};points.append(point)
                rank=(-point['saved_branch_gpu_seconds'],mse,objective,kind,alpha)
                if best_rank is None or rank<best_rank:
                    best_rank=rank;head.update(margin=margin,enabled=bool(exit.any()),profile=profile,reference_profile=profile,prefix=prefix,family=family,objective=objective,selection=point);best=(head,exit)
    return *best,points

def main():
    if (EXP/'frozen/READY.json').exists():raise RuntimeError('Already frozen')
    rows=list(map(json.loads,(EXP/'CLEAN_GENERATION.jsonl').read_text().splitlines()));paired=json.loads((DATA/'paired/MAP.json').read_text());primary=json.loads((EXP/'primary/MAP.json').read_text())
    needed=set(k for family in primary.values() for m in family.values() for k in m.values());missing=[k for k in needed if not (EXP/'primary/judgments'/('anonymous__'+k+'.json')).exists()]
    assert not missing,('Training grades incomplete',len(missing))
    fit=np.array([r['cascade_split']=='fit' for r in rows]);cal=~fit;groups=np.array([r['source_group_id'] for r in rows]);ready=json.loads((OLD/'frozen/READY.json').read_text());results={}
    for family in ['q3','q35','gemma4_e4b']:
        profile=ready['models'][family]['selected']['profile'];prefix=ready['models'][family]['selected']['prefix'];x=[];z=[];pd=[];sd=[];confidence=[];eligible=[];total=[];early_saving=[];join_saving=[];feature_cost=[]
        for r in rows:
            stem=hashlib.sha256(r['id'].encode()).hexdigest();record=json.loads((DATA/'evaluation'/family/'records'/(stem+'.json')).read_text());a=np.load(DATA/'evaluation'/family/'features'/(stem+'.npz'));v=pack(a['uncertainty'],a['hidden'],r['question'],record['first_answer'],record['feature_chunks']);visual,text=notes(family,r,record);x.append(v);z.append(augment(v,r['question'],record['first_answer'],visual,text));eligible.append(bool(record['first_answer'].strip()))
            pm=primary[family][r['id']];first=json.loads((EXP/'primary/judgments'/('anonymous__'+pm['first']+'.json')).read_text())['judge'];full=json.loads((EXP/'primary/judgments'/('anonymous__'+pm['full']+'.json')).read_text())['judge'];pd.append([float(first[k])-float(full[k]) for k in KEYS]);m=paired[family][r['id']]
            if m['equal']:sd.append([0.,0.,0.]);paired_first=first
            else:
                j=json.loads((DATA/'paired/judgments'/(m['key']+'.json')).read_text())['judge'];paired_first=j[m['first_slot']];sd.append([float(paired_first[k])-float(j[m['full_slot']][k]) for k in KEYS])
            confidence.append(float(all(first[k] and paired_first[k] for k in KEYS)))
            if r['cascade_split']=='calibration':
                trace=record['trace'];total.append(sum(t['generation_gpu_seconds'] for t in trace));feature_cost.append(sum(t.get('feature_gpu_seconds',0.) for t in trace));join_saving.append(sum(t['generation_gpu_seconds'] for t in trace if t['stage']=='solve'));early_saving.append(sum(t['generation_gpu_seconds'] for t in trace if t['stage'] in (['solve'] if profile=='fusion' else ['locate','ground','solve'])))
        x=np.asarray(x);z=np.asarray(z);pd=np.asarray(pd);sd=np.asarray(sd);gain=np.minimum(pd,sd).min(1);bad=np.asarray(confidence)<1;eligible=np.asarray(eligible);targets={'gain':gain,'confidence':np.asarray(confidence)};folds=list(GroupKFold(4).split(x[fit],groups=groups[fit]));early_saving=np.asarray(early_saving);join_saving=np.asarray(join_saving)
        early,ee,early_points=select_head(x,targets,bad,eligible[cal],fit,cal,folds,early_saving,profile,prefix,family,False)
        join,je,join_points=select_head(z,targets,bad,eligible[cal]&~ee,fit,cal,folds,join_saving,profile,prefix,family,True)
        exit=ee|je;assert not (exit&bad[cal]).any();forecast=100*(early_saving[ee].sum()+join_saving[je].sum()-sum(feature_cost))/sum(total);dest=EXP/'frozen'/family;dest.mkdir(parents=True,exist_ok=True);joblib.dump(early,dest/'early.joblib');joblib.dump(join,dest/'join.joblib')
        point={'profile':profile,'early_kind':early['kind'],'join_kind':join['kind'],'early_objective':early['objective'],'join_objective':join['objective'],'early_exits':int(ee.sum()),'join_exits':int(je.sum()),'n':int(cal.sum()),'observed_any_metric_harms_either_rubric':0,'primary_delta_pp':(100*(pd[cal]*exit[:,None]).mean(0)).tolist(),'paired_delta_pp':(100*(sd[cal]*exit[:,None]).mean(0)).tolist(),'branch_gpu_saving_forecast_percent_after_known_feature_cost':float(forecast),'promising':bool(forecast>=5)};results[family]=point
        atomic(dest/'SELECTION.json',{'early_candidates':early_points,'join_candidates':join_points,'selected_early':early['selection'],'selected_join':join['selection'],'calibration':point,'validation_loss_rule':'any non-fully-correct draft under either rubric forbids calibration exit, even when full pipeline is also wrong','test_outcomes_used':False});print(json.dumps({'family':family,**point}),flush=True)
    atomic(EXP/'frozen/READY.json',{'models':results,'all_models_promising':all(v['promising'] for v in results.values()),'fit':int(fit.sum()),'calibration':int(cal.sum()),'frozen_unix':time.time(),'clean_development_sha256':hashlib.sha256((EXP/'CLEAN_GENERATION.jsonl').read_bytes()).hexdigest(),'reserved81_outcomes_used':False,'prior73_outcomes_used_for_fit_or_calibration':False,'artifact_sha256':{f:{n:hashlib.sha256((EXP/'frozen'/f/(n+'.joblib')).read_bytes()).hexdigest() for n in ['early','join']} for f in results},'runtime_sha256':hashlib.sha256((ROOT/'systems/b145_strict_confidence_controller/runtime.py').read_bytes()).hexdigest()})
if __name__=='__main__':main()
