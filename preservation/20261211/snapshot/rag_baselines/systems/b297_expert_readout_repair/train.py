"""FIT-only last-layer repairs; validation predictions are never fitting targets.

Fixed recipe: RMS-normalized hidden vectors, L2 logistic heads C=1, equal
context weight split among its valid distinct proposals, 2000 iterations.
An affine old-logit control has only twelve fitted parameters. The frozen-base
feature control isolates whether the source adapter is necessary. This is a
readout diagnostic, not a demonstrated lower-cost online policy.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from systems.b156_native_source_clean_policy.native import read,atomic,write
from systems.b297_expert_readout_repair.features import HERE,CRITIC,ACTUAL
METRICS=['correct','factually_correct','complete']
ARMS=['joint','text','refined','fusion']

def main(family,source_labels=None,export_dtype=torch.float32):
    label_root=Path(source_labels) if source_labels is not None else ACTUAL/'teacher/source'
    if source_labels is not None:
        repair=json.loads((label_root.parent/'MERGE_AUDIT.json').read_text());assert repair['all_eight_preflights_passed'] and repair['old_valid_labels_never_overwritten'] and repair['no_held_source_or_benchmark_labels']
    source_map=json.loads((ACTUAL/'teacher/SOURCE_MAP.json').read_text());primary_map=json.loads((ACTUAL/'teacher/PRIMARY_MAP.json').read_text())
    guard=json.loads((ACTUAL/'teacher/SOURCE_PREFLIGHT_RESULT.json').read_text());assert guard['passed']
    from systems.b296_actual_expert_training.source_audit import SYSTEM
    assert guard['system_sha256']==hashlib.sha256(SYSTEM.encode()).hexdigest() and guard['fixture_sha256']==hashlib.sha256((ACTUAL/'teacher/SOURCE_PREFLIGHT.jsonl').read_bytes()).hexdigest()
    source_inputs={r['uid']:r for r in read(ACTUAL/'teacher/source_inputs.jsonl')};label_hashes={}
    rows=read(HERE/'inputs'/(family+'.jsonl'));assert len(rows)==363
    basehead=torch.load(CRITIC/'training'/family/'quality_head.pt',map_location='cpu',weights_only=True);w=basehead['weight'].numpy();b=basehead['bias'].numpy()
    withheld=json.loads((ACTUAL/'teacher/WITHHELD_QUESTIONS.json').read_text());blocked=set(withheld['ids'])
    train=[];held=[];unknown=0;coverage={a:0 for a in ARMS};hashes={}
    for row in rows:
        if row['split']=='fit' and row['id'] in blocked:continue
        stem=hashlib.sha256(row['id'].encode()).hexdigest();p=HERE/'features'/family/(stem+'.json');meta=json.loads(p.read_text());fp=p.with_suffix('.npz');assert meta['feature_file_sha256']==hashlib.sha256(fp.read_bytes()).hexdigest();z=np.load(fp);raw={k:z[k].astype(np.float64) for k in ['adapted','frozen']};raw['affine']=raw['adapted']@w.T+b
        assert meta['input_sha256']==hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
        hashes[row['id']]=hashlib.sha256(p.read_bytes()).hexdigest()
        if row['split']!='fit':held.append((row,meta,raw));continue
        if row['id'] in blocked:continue
        sm=source_map[family+'::'+row['id']];sp=label_root/(sm['uid']+'.json')
        assert sp.exists(),'Finish attempted source labels before fitting; invalid annotations remain unknown.'
        sv=json.loads(sp.read_text());assert sv['uid']==sm['uid'];label_hashes[str(sp)]=hashlib.sha256(sp.read_bytes()).hexdigest();labels={v['id']:v for v in sv['teacher'].get('candidates',[]) if isinstance(v,dict) and 'id' in v};valid=[]
        for i,text in enumerate(meta['unique_answers']):
            arms=[a for a in ARMS if meta['arm_indices'][a]==i];label_id=sm['arms'][arms[0]]
            if text.strip():assert next(v['text'] for v in source_inputs[sm['uid']]['candidates'] if v['id']==label_id)==text
            if not text.strip():sy=[0,0,0]
            elif label_id and sv['annotation_validity'].get(label_id) and labels.get(label_id,{}).get('label_valid') is True:sy=[int(labels[label_id][k]) for k in METRICS]
            else:unknown+=1;continue
            pp=ACTUAL/'teacher/primary'/(primary_map[family+'::'+arms[0]+'::'+row['id']]+'.json');label_hashes[str(pp)]=hashlib.sha256(pp.read_bytes()).hexdigest();pv=json.loads(pp.read_text())['judge'];py=[int(pv[k]) for k in METRICS]
            valid.append((i,sy,py));
            for a in arms:coverage[a]+=1
        for i,sy,py in valid:train.append(dict(id=row['id'],x={k:v[i] for k,v in raw.items()},source=sy,primary=py,weight=1/len(valid)))
    assert len({r['id'] for r in train})>=100 and all(coverage[a]>=50 for a in ARMS),'Insufficient audited expert coverage; do not fit sparse labels silently.'
    atomic(HERE/'training'/family/'LABEL_MANIFEST.json',dict(hashes=label_hashes,withheld_fit_questions=withheld))
    outputs=[]
    for feature,label in [('affine','source'),('adapted','source'),('frozen','source'),('adapted','primary')]:
        x=np.array([r['x'][feature] for r in train]);center=x.mean(0)
        # One scalar RMS scaling preserves hidden-vector geometry and avoids
        # over-amplifying tiny-variance channels on this small fitting pool.
        scale=float(np.sqrt(np.mean((x-center)**2)));assert scale>0
        x=(x-center)/scale;sample=np.array([r['weight'] for r in train]);sample*=len(sample)/sample.sum();y=np.array([r[label] for r in train]);heads=[]
        for k in range(3):
            assert len(np.unique(y[:,k]))==2
            model=LogisticRegression(C=1,solver='lbfgs',max_iter=2000,tol=1e-8,random_state=297);model.fit(x,y[:,k],sample_weight=sample);assert model.n_iter_[0]<2000,'Optimizer not converged';heads.append(dict(coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),iterations=int(model.n_iter_[0])))
        name=feature+'_'+label;pred=[]
        coefficients=np.array([h['coef'] for h in heads])/scale
        intercepts=np.array([h['intercept'] for h in heads])-coefficients@center
        if feature=='affine':
            folded_w=coefficients@w;folded_b=intercepts+coefficients@b
        else:folded_w=coefficients;folded_b=intercepts
        export=dict(weight=torch.tensor(folded_w,dtype=export_dtype),bias=torch.tensor(folded_b,dtype=export_dtype))
        folder=HERE/'training'/family;folder.mkdir(parents=True,exist_ok=True);torch.save(export,folder/(name+'_head.pt'));max_drift=0.
        for row,meta,raw in held:
            xx=(raw[feature]-center)/scale;expected=np.column_stack([1/(1+np.exp(-np.clip(xx@np.array(h['coef'])+h['intercept'],-50,50))) for h in heads]);hidden=raw['frozen' if feature=='frozen' else 'adapted'];probs=torch.sigmoid(torch.nn.functional.linear(torch.tensor(hidden,dtype=export_dtype),export['weight'],export['bias'])).numpy();max_drift=max(max_drift,float(np.max(np.abs(probs-expected))));assert np.allclose(probs,expected,atol=1e-5,rtol=0), 'Folded linear export changed readout probabilities'
            pred.append(dict(id=row['id'],probabilities={a:probs[meta['arm_indices'][a]].tolist() for a in ARMS},curriculum=row['curriculum'],source_group_id=row['source_group_id']))
        atomic(HERE/'training'/family/(name+'.json'),dict(feature=feature,label=label,heads=heads,center=center.tolist(),scale=scale,fitted_contexts=len({r['id'] for r in train}),fitted_unique_proposals=len(train),unknown_source_proposals=unknown,coverage=coverage,no_validation_weight_updates=True,fixed_C=1,no_hyperparameter_search=True,feature_manifest_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),source_preflight=guard));write(HERE/'predictions'/family/(name+'.jsonl'),pred);outputs.append(name)
        atomic(folder/(name+'_EXPORT.json'),dict(weight_sha256=hashlib.sha256((folder/(name+'_head.pt')).read_bytes()).hexdigest(),max_probability_drift=max_drift,head_parameters=int(export['weight'].numel()+export['bias'].numel()),dtype=str(export_dtype),single_linear_source_quality_head=True,no_extra_online_preprocessing_layer=True,requires_existing_source_adapter=feature!='frozen',no_qa_weight_updates=True))
    atomic(HERE/'training'/family/'COMPLETE.json',dict(variants=outputs,fit_questions_only=True,not_an_online_cost_result=True));print(json.dumps(dict(family=family,variants=outputs,coverage=coverage,unknown=unknown)))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);main(p.parse_args().family)
