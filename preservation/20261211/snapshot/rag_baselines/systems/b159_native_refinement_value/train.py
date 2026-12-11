"""Tiny family-specific value probes on identical native FIT question pools."""
import hashlib,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss,roc_auc_score
from systems.b159_native_refinement_value.collect import HERE,SOURCE,ROOT,FORMAT
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b158_native_continuation_value.report import screen,KEYS

def fit_probe(x,y,groups):
    assert len(set(y))==2,'A value probe needs both harmful and nonharmful FIT continuations'
    trials=[]
    for c in [.001,.01,.1,1.,10.]:
        losses=[]
        for train,valid in GroupKFold(n_splits=5).split(x,y,groups):
            scale=StandardScaler().fit(x[train]);model=LogisticRegression(C=c,class_weight='balanced',max_iter=2000,random_state=159)
            model.fit(scale.transform(x[train]),y[train]);p=model.predict_proba(scale.transform(x[valid]))[:,1]
            losses.append(float(log_loss(y[valid],p,labels=[0,1])))
        trials.append(dict(C=c,grouped_cv_log_loss=float(np.mean(losses))))
    best=min(trials,key=lambda r:(r['grouped_cv_log_loss'],r['C']));scale=StandardScaler().fit(x)
    model=LogisticRegression(C=best['C'],class_weight='balanced',max_iter=2000,random_state=159).fit(scale.transform(x),y)
    return scale,model,trials,best

def main():
    oldmap=json.loads((SOURCE/'teacher/MAP.json').read_text());fullmap=json.loads((HERE/'teacher/MAP.json').read_text())
    calroot=ROOT/'experiments/b158_native_continuation_value';calmap=json.loads((calroot/'teacher/MAP.json').read_text());result={}
    for family in ['q3','q35','gemma4_e4b']:
        xs=[];ys=[];source_ys=[];groups=[];ids=[]
        for path in sorted((HERE/'features/fit'/family).glob('*.json')):
            row=json.loads(path.read_text())
            if not row['eligible']:continue
            qid=row['question_id'];m=oldmap['fit::'+family+'::'+row['prefix']+'::'+qid]
            before=json.loads((SOURCE/'teacher/primary'/(m['primary']+'.json')).read_text())['judge']
            after=json.loads((HERE/'teacher/primary'/(fullmap[family+'::'+qid]+'.json')).read_text())['judge']
            y=int(any(int(after[k])>int(before[k]) for k in KEYS))
            supported=json.loads((SOURCE/'teacher/support'/(m['support']+'.json')).read_text())['supported']
            source_ys.append(int(not (all(int(before[k]) for k in KEYS) and supported)))
            xs.append(np.load(path.with_suffix('.npz'))['x']);ys.append(y);groups.append(row['source_group_id']);ids.append(row['id'])
        x=np.asarray(xs,dtype=np.float64);y=np.asarray(ys);scale,model,trials,best=fit_probe(x,y,np.asarray(groups))
        dest=HERE/'heads'/family;dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'value.npz',mean=scale.mean_,scale=scale.scale_,coef=model.coef_[0],intercept=model.intercept_[0])
        atomic(dest/'TRAINING_RESULT.json',dict(fit_questions=512,fit_states=len(y),fit_papers=len(set(groups)),class_counts={str(v):int((y==v).sum()) for v in [0,1]},
            feature_format=FORMAT,selected=best,grouped_cv=trials,weight_labels='1 iff continuing improves any primary metric, otherwise0; includes wrong-but-unchanged cases as nonharmful, not correct.',
            frozen_reader_and_feature_encoder=True,calibration_or_confirmation_updates=False,feature_rows_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
        values={};rows=read(SOURCE/'data'/(family+'_calibration.jsonl'))
        for r in rows:
            stem=hashlib.sha256(r['id'].encode()).hexdigest();path=HERE/'features/calibration'/family/(stem+'.json');meta=json.loads(path.read_text())
            if meta['eligible']:
                a=np.load(path.with_suffix('.npz'))['x'].astype(np.float64);p=float(model.predict_proba(scale.transform(a[None]))[0,1]);v=dict(logit_margin=-p,gpu_seconds=meta['probe']['gpu_seconds'],wall_seconds=meta['probe']['wall_seconds'],input_tokens=meta['probe']['input_tokens'])
            else:v=dict(logit_margin=-1e30,gpu_seconds=0.,wall_seconds=0.,input_tokens=0)
            value=dict(id=r['id'],eligible=meta['eligible'],policy=v);values[r['id']]=value;atomic(HERE/'calibration'/family/(stem+'.json'),value)
        refs={v['id']:v for v in [json.loads(p.read_text()) for p in (calroot/'reference'/family).glob('*.json')]}
        full={qid:[int(json.loads((calroot/'teacher/primary'/(calmap[family+'::'+qid]+'.json')).read_text())['judge'][k]) for k in KEYS] for qid in refs}
        summary=screen(rows,values,refs,full);result[family]=summary
        atomic(dest/'CALIBRATION.json',summary)
        # Matched target ablation: same examples, states, optimizer, CV and
        # calibration rule; only the FIT target changes to absolute quality.
        control_y=np.asarray(source_ys)
        cs,cm,ct,cb=fit_probe(x,control_y,np.asarray(groups))
        np.savez_compressed(dest/'source_control.npz',mean=cs.mean_,scale=cs.scale_,coef=cm.coef_[0],intercept=cm.intercept_[0])
        control_values={}
        for r in rows:
            stem=hashlib.sha256(r['id'].encode()).hexdigest();path=HERE/'features/calibration'/family/(stem+'.json');meta=json.loads(path.read_text())
            value=dict(values[r['id']],policy=dict(values[r['id']]['policy']))
            if meta['eligible']:
                a=np.load(path.with_suffix('.npz'))['x'].astype(np.float64)
                value['policy']['logit_margin']=-float(cm.predict_proba(cs.transform(a[None]))[0,1])
            control_values[r['id']]=value
            atomic(HERE/'calibration_source_control'/family/(stem+'.json'),value)
        control=screen(rows,control_values,refs,full)
        atomic(dest/'SOURCE_CONTROL.json',dict(target='1 iff draft is not fully correct, factual, complete and source-supported',
            selected=cb,grouped_cv=ct,class_counts={str(v):int((control_y==v).sum()) for v in [0,1]},
            same_fit_states_features_and_grouping=True,calibration=control))
        summary['matched_source_target_control']=control
        # Cheap value-of-refinement control: only already-observed token counts,
        # root identity, answer length and retrieval overlap. No source forward,
        # confidence logits, teacher, generated rationale or hidden-state read.
        mx=x[:,-11:];ms,mm,mt,mb=fit_probe(mx,y,np.asarray(groups))
        np.savez_compressed(dest/'metadata_value.npz',mean=ms.mean_,scale=ms.scale_,coef=mm.coef_[0],intercept=mm.intercept_[0])
        metadata_values={}
        for r in rows:
            stem=hashlib.sha256(r['id'].encode()).hexdigest();path=HERE/'features/calibration'/family/(stem+'.json');meta=json.loads(path.read_text())
            value=dict(values[r['id']],policy=dict(logit_margin=-1e30,gpu_seconds=0.,wall_seconds=0.,input_tokens=0))
            if meta['eligible']:
                a=np.load(path.with_suffix('.npz'))['x'][-11:].astype(np.float64)
                value['policy']['logit_margin']=-float(mm.predict_proba(ms.transform(a[None]))[0,1])
            metadata_values[r['id']]=value
            atomic(HERE/'calibration_metadata'/family/(stem+'.json'),value)
        metadata=screen(rows,metadata_values,refs,full)
        atomic(dest/'METADATA_CONTROL.json',dict(target='same refinement-value FIT target',selected=mb,grouped_cv=mt,
            no_additional_model_forward=True,feature_dimensions=11,calibration=metadata))
        summary['zero_forward_metadata_control']=metadata
    atomic(HERE/'VALUE_PROBE_COMPARISON.json',dict(models=result,weights_fit_on_native_training_only=True,confirmation_used=False,success_demonstrated=False,requires_actual_matched_measurement=True))
    return result

if __name__=='__main__':main()
