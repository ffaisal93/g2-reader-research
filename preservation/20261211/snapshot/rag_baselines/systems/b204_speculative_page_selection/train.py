"""Distill the existing planning/LOCATE action, not sparse final-answer utility.

Inputs are available before the draft: query, retrieved page scores and page
text. Raw document identifiers, target source metadata and answers are absent.
Only high-confidence exact page-subset predictions may bypass the two planning
calls. Ambiguous cases retain the original SEARCH/LOCATE path.
"""
import hashlib,json,re,time
from collections import Counter
from pathlib import Path
import joblib,numpy as np
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.model_selection import GroupKFold
from systems.b156_native_source_clean_policy.native import read,atomic
ROOT=Path('/lustre/orion/lrn088/scratch/faisalf/rag_baselines');SOURCE=ROOT/'experiments/b156_native_source_clean_policy';BANK=ROOT/'experiments/b194_joint_reuse_value';HERE=ROOT/'experiments/b204_speculative_page_selection'
STOP=set('the a an and or of to in on for is are was were be by with from as at this that it its which what how does do did have has can'.split())
def words(text):return re.findall(r'[a-z0-9]+',text.lower())
def ratio(a,b):return len(a&b)/max(1,len(a))

def features(row,ranking,page_texts):
    q=words(row['question']);qw=set(q)-STOP;nums=set(re.findall(r'\d+(?:\.\d+)?',row['question']));allw=[words(s) for s in page_texts];sets=[set(t)-STOP for t in allw];qphrases=set(zip(q,q[1:]));scores=np.asarray([r['score'] for r in ranking['retrieval']],dtype=float);mean=max(abs(scores.mean()),1e-9)
    out=[len(q),len(qw),len(nums),len(row['question']),len({p['document_id'] for p in row['candidate_pages']})]
    out.extend(float(token in q) for token in ['what','which','how','why','when','where','who','many','much','difference','compare','between','both','all','and','or','than','highest','lowest','more','less','parameters','model','table','figure','results'])
    bm=[]
    for tokens in allw:
        counts=Counter(tokens);length=max(1,len(tokens));value=0.
        for token in qw:
            df=sum(token in s for s in sets);idf=np.log(1+(5-df+.5)/(df+.5));tf=counts[token];value+=idf*tf*2.5/(tf+1.5*(.25+.75*length/max(1,np.mean(list(map(len,allw))))))
        bm.append(value)
    normal=max(max(bm),1e-9)
    for i,(tokens,s,page) in enumerate(zip(allw,sets,row['candidate_pages'])):
        phrases=set(zip(tokens,tokens[1:]));pn=set(re.findall(r'\d+(?:\.\d+)?',page_texts[i]));others=[j for j in range(5) if j!=i]
        out.extend([scores[i]/mean,(scores[i]-scores[0])/mean,bm[i]/normal,ratio(qw,s),ratio(s,qw),ratio(qphrases,phrases),ratio(nums,pn),len(tokens)/1000,
            len(page_texts[i])/5000,page['page_index']/100,any(page['document_id']==row['candidate_pages'][j]['document_id'] for j in others),
            max(ratio(s,sets[j]) for j in others)])
    x=np.asarray(out,dtype=float);assert np.isfinite(x).all();return x

def load(split,family):
    rows=read(SOURCE/'splits'/split/'generation.jsonl');source={r['id']:r for r in rows};metadata={r['document']:r for r in read(SOURCE/'splits'/split/'pdf_manifest.jsonl')};cache={};x=[];y=[];groups=[];ids=[]
    for p in sorted((BANK/'states'/split/family).glob('*.json')):
        teacher=json.loads(p.read_text());row=source[teacher['id']];ranking=json.loads((SOURCE/'splits'/split/'retrieval/records'/(row['id']+'.json')).read_text());texts=[]
        for page in row['candidate_pages']:
            d=page['document_id']
            if d not in cache:cache[d]=json.loads((SOURCE/'extraction'/d/(metadata[d]['pdf_sha256']+'.json')).read_text())['pages']
            texts.append(cache[d][page['page_index']])
        vector=features(row,ranking,texts);poison=dict(row,document_id='NO_GOLD',reference_answer='NO_GOLD',source_group_id='NO_GROUP');assert np.array_equal(vector,features(poison,ranking,texts))
        mask=sum(1<<i for i,page in enumerate(row['candidate_pages']) if page['id'] in teacher['selected_pages']);assert 1<=mask<=31
        x.append(vector);y.append(mask);groups.append(teacher['source_group_id']);ids.append(teacher['id'])
    return np.asarray(x),np.asarray(y),groups,ids

def fit(x,y,kind):
    cls=ExtraTreesClassifier if kind=='extra' else RandomForestClassifier
    model=cls(n_estimators=256,max_depth=None,min_samples_leaf=3,max_features=.7,n_jobs=4,random_state=204)
    model.fit(x,y);return model

def main():
    atomic(HERE/'PROTOCOL.json',dict(created_unix=time.time(),training_questions=512,calibration_questions=128,teacher_action='Actual frozen reader SEARCH+LOCATE selected page subset',
        learners=['ExtraTrees256_leaf3','RandomForest256_leaf3'],learner_selection='FIT paper-grouped fivefold exact subset accuracy',
        acceptance='Maximum CAL coverage with zero action mismatches; otherwise retain expert SEARCH/LOCATE.',
        online_inputs='Original question, actual top5 visual retrieval scores and their page text; no draft, future answers, raw source IDs or target source metadata.',
        online_teacher=False,online_additional_LLM_calls=0,confirmation_used=False,note='Zero observed CAL action errors is not a population guarantee; independent action/answer parity and actual cost are required.'))
    results={}
    for family in ['q3','q35']:
        x,y,groups,ids=load('fit',family);cx,cy,cgroups,cids=load('calibration',family);trials=[]
        for kind in ['extra','forest']:
            pred=np.zeros_like(y)
            for tr,va in GroupKFold(5).split(x,y,groups):pred[va]=fit(x[tr],y[tr],kind).predict(x[va])
            trials.append(dict(kind=kind,fit_oof_exact_action_accuracy=float(np.mean(pred==y))))
        best=max(trials,key=lambda r:r['fit_oof_exact_action_accuracy']);model=fit(x,y,best['kind']);prob=model.predict_proba(cx);pred=model.classes_[prob.argmax(1)];confidence=prob.max(1);order=np.argsort(-confidence,kind='stable');eligible=[]
        for n in range(129):
            if 0<n<128 and confidence[order[n-1]]==confidence[order[n]]:continue
            if np.all(pred[order[:n]]==cy[order[:n]]):eligible.append(n)
        n=max(eligible);tau=float((confidence[order[n-1]]+confidence[order[n]])/2) if 0<n<128 else (1.000001 if n==0 else -1.)
        accepted=confidence>tau;out=dict(learner=best,trials=trials,calibration_action_accuracy=float(np.mean(pred==cy)),accepted_cases=int(accepted.sum()),accepted_exact_action_accuracy=float(np.mean(pred[accepted]==cy[accepted])) if accepted.any() else None,threshold=tau,accepted_mean_ground_pages=float(np.mean([int(v).bit_count() for v in pred[accepted]])) if accepted.any() else None,
            online_extra_model_forwards=0,confirmation_used=False,actual_pipeline_not_yet_measured=True)
        folder=HERE/family;folder.mkdir(exist_ok=True);joblib.dump(dict(model=model,threshold=tau),folder/'selector.joblib');np.savez_compressed(folder/'CAL.npz',ids=np.asarray(cids),truth=cy,prediction=pred,confidence=confidence,accepted=accepted)
        atomic(folder/'RESULTS.json',out);results[family]=out;print(json.dumps(dict(family=family,**out)),flush=True)
    atomic(HERE/'RESULTS.json',dict(models=results,verified_success=False,confirmation_used=False))

if __name__=='__main__':main()
