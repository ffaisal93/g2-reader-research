#!/usr/bin/env python3
"""Train and freeze a question-only taxonomy router using training labels only."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import joblib, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

HEADS=('planning_structure','answer_cardinality','terminal_operation','question_form')
def read(p): return [json.loads(x) for x in p.open() if x.strip()]
def specialist(r): return r['terminal_operation'] in {'arithmetic','counting_aggregation'} or (r['answer_cardinality']=='pair' and r['terminal_operation'] in {'mixed','explanation'})
def model():
    return Pipeline([('features',FeatureUnion([
      ('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=30000,sublinear_tf=True)),
      ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=40000,sublinear_tf=True))])),
      ('classifier',LogisticRegression(max_iter=3000,class_weight='balanced',C=2.0))])
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--train',type=Path,required=True);ap.add_argument('--eval',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    tr,ev=read(a.train),read(a.eval); a.output.mkdir(parents=True,exist_ok=True); (a.output/'models').mkdir(exist_ok=True)
    x=[r['question'] for r in tr]; xe=[r['question'] for r in ev]; groups=np.array([r['document_id'] for r in tr]); cv=GroupKFold(5)
    oof={}; ep={r['id']:{} for r in ev}; heads={}
    for head in HEADS:
        y=np.array([r[head] for r in tr]); clf=model(); pred=cross_val_predict(clf,x,y,groups=groups,cv=cv,n_jobs=5); oof[head]=pred
        clf.fit(x,y); pe=clf.predict(xe); joblib.dump(clf,a.output/'models'/f'{head}.joblib')
        heads[head]={'training_grouped_oof_accuracy':float(accuracy_score(y,pred)),'classes':[str(z) for z in clf.classes_]}
        for r,v in zip(ev,pe): ep[r['id']][head]=str(v)
    yroute=np.array([specialist(r) for r in tr]); direct=model(); dp=cross_val_predict(direct,x,yroute,groups=groups,cv=cv,n_jobs=5); direct_acc=float(accuracy_score(yroute,dp)); direct.fit(x,yroute); joblib.dump(direct,a.output/'models'/'specialist_eligible.joblib')
    derived=np.array([p in {'arithmetic','counting_aggregation'} or (c=='pair' and p in {'mixed','explanation'}) for p,c in zip(oof['terminal_operation'],oof['answer_cardinality'])]); derived_acc=float(accuracy_score(yroute,derived))
    method='direct_binary_head' if direct_acc>=derived_acc else 'derived_from_predicted_taxonomy'
    de=direct.predict(xe)
    with (a.output/'eval_predictions.jsonl').open('w') as h:
        for r,d in zip(ev,de):
            p=ep[r['id']]; route=bool(d) if method=='direct_binary_head' else (p['terminal_operation'] in {'arithmetic','counting_aggregation'} or (p['answer_cardinality']=='pair' and p['terminal_operation'] in {'mixed','explanation'}))
            h.write(json.dumps({'id':r['id'],**p,'specialist_eligible':route},ensure_ascii=False)+'\n')
    freeze={'status':'FROZEN_BEFORE_EVALUATION','evaluation_outcomes_used':False,'training_records':len(tr),'group_folds':5,'heads':heads,'router_candidates':{'direct_binary_oof_accuracy':direct_acc,'derived_taxonomy_oof_accuracy':derived_acc},'selected_router':method}
    raw=json.dumps(freeze,sort_keys=True).encode(); freeze['sha256']=hashlib.sha256(raw).hexdigest(); (a.output/'FROZEN_POLICY.json').write_text(json.dumps(freeze,indent=2)+'\n')
    print(json.dumps(freeze,indent=2))
if __name__=='__main__': main()
