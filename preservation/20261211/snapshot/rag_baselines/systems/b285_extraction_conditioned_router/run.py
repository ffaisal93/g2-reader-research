"""TRAIN-only test of routing from observable extraction quality.

No question references, model answers, source IDs, dataset tags, or teacher
signals enter router features. Labels are actual independently generated actor
outcomes, not synthetic counterfactual answer pairs. Same algorithm per reader.
"""
import hashlib,json,re,time
from collections import Counter
import numpy as np
from sklearn.tree import DecisionTreeRegressor,export_text
from sklearn.model_selection import GroupKFold
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic

HERE=ROOT/'experiments/b285_extraction_conditioned_router'
NATIVE=ROOT/'experiments/b274_source_view_operator_probe'
CHART=ROOT/'experiments/b283_human_chart_expert_rollouts'
FAMILIES=['q3','q35','gemma4_e4b']

def features(r):
    chunks=r['policy_chunks'];texts=[c['text'] for c in chunks];text='\n'.join(texts);words=re.findall(r'\w+',text.lower());question=re.findall(r'\w+',r['question'].lower());lines=[s.strip() for s in text.split('\n') if s.strip()];numeric=[w for w in words if any(c.isdigit() for c in w)];counts=Counter(words)
    stop={'what','which','is','the','a','an','of','in','on','for','and','to','are','was','were','how','does','do','did','as','by','with','that','this','it'};keywords=set(question)-stop
    values=dict(log_text_chars=np.log1p(len(text)),log_words=np.log1p(len(words)),chunks=len(chunks),pages=len(r['candidate_pages']),unique_word_fraction=len(counts)/max(1,len(words)),digit_word_fraction=len(numeric)/max(1,len(words)),short_line_fraction=sum(len(s.split())<=3 for s in lines)/max(1,len(lines)),mean_line_words=np.mean([len(s.split()) for s in lines]) if lines else 0.,question_keyword_coverage=sum(w in counts for w in keywords)/max(1,len(keywords)),log_question_words=np.log1p(len(question)),fallback_fraction=np.mean(['tesseract' in c.get('text_method','').lower() or 'ocr' in c.get('text_method','').lower() for c in chunks]),question_numeric_fraction=sum(any(c.isdigit() for c in w) for w in question)/max(1,len(question)),question_chart_terms=float(bool(set(question)&{'chart','graph','figure','table','bar','bars','axis','plotted','plot'})),question_calculation_terms=float(bool(set(question)&{'total','sum','difference','average','percentage','percent','ratio','many','count','more','less'})))
    return values

def data(family):
    folds=json.loads((ROOT/'experiments/b279_order_balanced_source_selector/FOLDS.json').read_text());train=set(folds['actual_train_questions']);check=set(folds['check_questions']);meta={r['id']:r for r in read(NATIVE/'INPUTS.jsonl')};nm=json.loads((NATIVE/'teacher/MAP.json').read_text());cm=json.loads((CHART/'teacher/MAP.json').read_text());rows=[]
    def quality(folder,uid):return [int((j:=json.loads((folder/'teacher/primary'/(uid+'.json')).read_text())['judge'])[k]) for k in ['correct','factually_correct','complete']]
    for qid,r in meta.items():
        if qid not in train|check:continue
        q={arm:quality(NATIVE,nm[family+'::'+tag+'::'+qid]) for arm,tag in [('joint','joint_neutral'),('text','text_neutral')]}
        rows.append(dict(r,domain='native',split='fit' if qid in train else 'check',quality=q))
    charts=sorted(read(CHART/'INPUTS.jsonl'),key=lambda r:hashlib.sha256(('extraction285'+r['source_group_id']).encode()).hexdigest())
    for i,r in enumerate(charts):
        q={arm:quality(CHART,cm[family+'::'+arm+'::'+r['id']]) for arm in ['joint','text']}
        rows.append(dict(r,domain='chart',split='fit' if i<64 else 'check',quality=q))
    return rows

def source_groups(rows):
    parent=list(range(len(rows)));seen={}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        for d in {r['source_group_id']}|{p['document_id'] for p in r['candidate_pages']}|{c['document_id'] for c in r['policy_chunks']}:
            if d in seen:parent[find(i)]=find(seen[d])
            else:seen[d]=i
    return np.asarray([find(i) for i in range(len(rows))])

def main():
    results={}
    for family in FAMILIES:
        rows=data(family);ff=[features(r) for r in rows];names=list(ff[0]);x=np.asarray([[r[k] for k in names] for r in ff]);j=np.asarray([r['quality']['joint'] for r in rows]);t=np.asarray([r['quality']['text'] for r in rows]);y=t-j;fit=np.asarray([r['split']=='fit' for r in rows]);ids=np.flatnonzero(fit);groups=source_groups([rows[i] for i in ids]);splits=list(GroupKFold(5).split(ids,groups=groups));candidates=[]
        for depth in [1,2,3]:
            for leaf in [10,20]:
                pred=np.empty_like(y[fit],dtype=float)
                for a,b in splits:
                    model=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=leaf,random_state=285);model.fit(x[ids[a]],y[ids[a]]);pred[b]=model.predict(x[ids[b]])
                selected=np.where((pred.mean(1)>0)[:,None],t[fit],j[fit]);candidates.append(dict(depth=depth,leaf=leaf,cv_avg3=float(selected.mean()),cv_mse=float(np.square(pred-y[fit]).mean())))
        best=max(candidates,key=lambda c:(c['cv_avg3'],-c['depth'],c['leaf'],-c['cv_mse']));model=DecisionTreeRegressor(max_depth=best['depth'],min_samples_leaf=best['leaf'],random_state=285);model.fit(x[fit],y[fit]);delta=model.predict(x);take=delta.mean(1)>0;policy=np.where(take[:,None],t,j);result={}
        for domain in ['native','chart','all']:
            mask=(~fit)&np.asarray([domain=='all' or r['domain']==domain for r in rows]);result[domain]=dict(n=int(mask.sum()),text_routes=int(take[mask].sum()),percent={k:(100*v[mask].mean(0)).tolist() for k,v in dict(joint=j,text=t,policy=policy).items()},avg3={k:float(100*v[mask].mean()) for k,v in dict(joint=j,text=t,policy=policy).items()})
        out=HERE/family;out.mkdir(parents=True,exist_ok=True);(out/'TREE.txt').write_text(export_text(model,feature_names=names));atomic(out/'CONFIG.json',dict(best=best,fit_cv=candidates,features=names,threshold=0,training_rows=int(fit.sum()),source_components=len(set(groups)),same_algorithm_all_models=True));write(out/'DECISIONS.jsonl',[dict(id=r['id'],split=r['split'],domain=r['domain'],features=f,choose_text=bool(take[i]),predicted_delta=delta[i].tolist()) for i,(r,f) in enumerate(zip(rows,ff))]);results[family]=result
    atomic(HERE/'RESULTS.json',dict(models=results,no_model_calls_for_routing=True,train_only_fit_and_cross_validation=True,old_native_check_previously_inspected=True,chart_source_split_within_official_train=True,no_fresh_confirmation_or_serving_cost_claim=True,quality_labels_reference_conditioned=True,no_question_answers_or_source_ids_in_features=True))
    print(json.dumps(results))

if __name__=='__main__':main()
