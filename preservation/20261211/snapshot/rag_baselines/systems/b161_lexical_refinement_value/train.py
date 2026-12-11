"""CPU-only lexical value probe; vocabulary and optimization see FIT only."""
import hashlib,json,time
from pathlib import Path
import joblib,numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from systems.b159_native_refinement_value.collect import HERE as PREVIOUS,SOURCE,ROOT
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b158_native_continuation_value.report import screen,KEYS
HERE=ROOT/'experiments/b161_lexical_refinement_value'

def observed_text(question,draft,raw):
    return 'Question: '+question+'\nCandidate answer: '+draft+'\nAlready generated response: '+raw

def vectorizer():
    return TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=20000,sublinear_tf=True)

def features(vec,scale,texts,metadata):
    return hstack([vec.transform(texts),csr_matrix(scale.transform(metadata))],format='csr')

def fit(texts,metadata,y,groups):
    cs=[.01,.1,1.,10.];losses={c:[] for c in cs}
    for train,valid in GroupKFold(5).split(metadata,y,groups):
        vec=vectorizer().fit([texts[i] for i in train]);scale=StandardScaler().fit(metadata[train])
        tx=features(vec,scale,[texts[i] for i in train],metadata[train]);vx=features(vec,scale,[texts[i] for i in valid],metadata[valid])
        for c in cs:
            model=LogisticRegression(C=c,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=161).fit(tx,y[train])
            losses[c].append(float(log_loss(y[valid],model.predict_proba(vx)[:,1],labels=[0,1])))
    trials=[dict(C=c,grouped_cv_log_loss=float(np.mean(losses[c]))) for c in cs]
    best=min(trials,key=lambda v:(v['grouped_cv_log_loss'],v['C']))
    vec=vectorizer().fit(texts);scale=StandardScaler().fit(metadata)
    model=LogisticRegression(C=best['C'],class_weight='balanced',solver='liblinear',max_iter=2000,random_state=161).fit(features(vec,scale,texts,metadata),y)
    return dict(vectorizer=vec,metadata_scale=scale,model=model),trials,best

def main():
    mapping=json.loads((SOURCE/'teacher/MAP.json').read_text());fullmap=json.loads((PREVIOUS/'teacher/MAP.json').read_text())
    calroot=ROOT/'experiments/b158_native_continuation_value';calmap=json.loads((calroot/'teacher/MAP.json').read_text());result={}
    generation={split:{r['id']:r for r in read(SOURCE/'splits'/split/'generation.jsonl')} for split in ['fit','calibration']}
    spec=dict(hypothesis='Learn continuation value from already-generated question, candidate, rationale and cheap metadata, with no extra neural forward.',
        fit_question_pool=512,development_questions=128,fresh_confirmation_used=False,
        no_new_questions_or_teacher_labels=True,vocabulary_and_scaler_fit_within_each_source_grouped_cv_fold=True,
        classifier='L2 logistic regression; class balanced; C in [.01,.1,1,10], chosen by FIT paper-grouped log loss',
        inference_features='Question + candidate + raw root generation; the 11 existing metadata features; no source-prefill logits, gold/reference/future answers, or target paper IDs',
        no_online_teacher_or_model_call=True,success_demonstrated=False)
    atomic(HERE/'EXPERIMENT_SPEC.json',spec)
    for family in ['q3','q35','gemma4_e4b']:
        start=time.perf_counter();texts=[];meta=[];ys=[];groups=[];ids=[]
        for path in sorted((PREVIOUS/'features/fit'/family).glob('*.json')):
            r=json.loads(path.read_text())
            if not r['eligible']:continue
            qid=r['question_id'];m=mapping['fit::'+family+'::'+r['prefix']+'::'+qid];old=json.loads(Path(m['prefix_record']).read_text())
            before=json.loads((SOURCE/'teacher/primary'/(m['primary']+'.json')).read_text())['judge']
            after=json.loads((PREVIOUS/'teacher/primary'/(fullmap[family+'::'+qid]+'.json')).read_text())['judge']
            texts.append(observed_text(generation['fit'][qid]['question'],old['draft'],old['raw_prefix']))
            meta.append(np.load(path.with_suffix('.npz'))['x'][-11:]);ys.append(int(any(int(after[k])>int(before[k]) for k in KEYS)))
            groups.append(r['source_group_id']);ids.append(r['id'])
        bundle,trials,best=fit(texts,np.asarray(meta),np.asarray(ys),np.asarray(groups))
        dest=HERE/'heads'/family;dest.mkdir(parents=True,exist_ok=True);joblib.dump(bundle,dest/'lexical.joblib')
        atomic(dest/'TRAINING_RESULT.json',dict(fit_states=len(ys),fit_papers=len(set(groups)),selected=best,grouped_cv=trials,
            fit_class_counts={str(v):ys.count(v) for v in [0,1]},fit_only=True,no_calibration_or_confirmation_weight_updates=True,
            training_seconds=time.perf_counter()-start,feature_dimension=int(bundle['model'].coef_.shape[1]),
            fit_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
        rows=read(SOURCE/'data'/(family+'_calibration.jsonl'));values={}
        for r in rows:
            uid=r['id'];stem=hashlib.sha256(uid.encode()).hexdigest();feature=json.loads((PREVIOUS/'features/calibration'/family/(stem+'.json')).read_text())
            policy=dict(logit_margin=-1e30,gpu_seconds=0.,wall_seconds=0.,input_tokens=0)
            if feature['eligible']:
                m=mapping['calibration::'+family+'::'+r['prefix']+'::'+r['question_id']];old=json.loads(Path(m['prefix_record']).read_text())
                raw=observed_text(r['question'],r['draft'],old['raw_prefix']);metadata=np.load(PREVIOUS/'features/calibration'/family/(stem+'.npz'))['x'][-11:]
                tick=time.perf_counter();x=features(bundle['vectorizer'],bundle['metadata_scale'],[raw],metadata[None])
                policy.update(logit_margin=-float(bundle['model'].predict_proba(x)[0,1]),wall_seconds=time.perf_counter()-tick)
            values[uid]=dict(id=uid,eligible=feature['eligible'],policy=policy);atomic(HERE/'calibration'/family/(stem+'.json'),values[uid])
        refs={r['id']:r for r in [json.loads(p.read_text()) for p in (calroot/'reference'/family).glob('*.json')]}
        full={qid:[int(json.loads((calroot/'teacher/primary'/(calmap[family+'::'+qid]+'.json')).read_text())['judge'][k]) for k in KEYS] for qid in refs}
        result[family]=screen(rows,values,refs,full);atomic(dest/'CALIBRATION.json',result[family])
        print(json.dumps(dict(family=family,development_exits=result[family]['best']['exits'],cost_is_forecast_only=True)),flush=True)
    atomic(HERE/'RESULTS.json',dict(models=result,fresh_confirmation_used=False,success_demonstrated=False,requires_measured_serving=True))

if __name__=='__main__':main()
