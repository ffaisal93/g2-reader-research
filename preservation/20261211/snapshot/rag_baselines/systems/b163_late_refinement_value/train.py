"""CPU-only late gate on existing drafts and independent evidence branches."""
import hashlib,json,re,time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from systems.b159_native_refinement_value.collect import HERE as PREVIOUS,SOURCE,ROOT
from systems.b159_native_refinement_value.train import fit_probe
from systems.b156_native_source_clean_policy.native import read,atomic
from systems.b158_native_continuation_value.report import KEYS
from systems.b104_visdom_reader.run_visdom import extract_sections
HERE=ROOT/'experiments/b163_late_refinement_value'

def words(text):return set(w for w in re.findall(r'\w+',text.lower()) if len(w)>2 and w not in ENGLISH_STOP_WORDS)
def nums(text):return set(re.findall(r'(?<!\w)[+-]?\d+(?:\.\d+)?%?',text))
def compare(a,b):
    wa,wb=words(a),words(b);na,nb=nums(a),nums(b)
    return [len(wa&wb)/max(1,len(wa)),len(wa&wb)/max(1,len(wb)),len(wa&wb)/max(1,len(wa|wb)),
            len(na),len(nb),len(na&nb)/max(1,len(na)),len(na-nb),float(bool(na) and na==nb)]

def features(question,draft,notes,metadata):
    # Notes are prior branch outputs, never the final solver response. Separate
    # notes retain disagreement information lost by concatenating them.
    assert len(notes)==2
    values=list(np.asarray(metadata,dtype=float))+[len(draft),len(notes[0]),len(notes[1]),len(words(question)),len(nums(question))]
    for left,right in [(question,draft),(question,notes[0]),(question,notes[1]),(draft,notes[0]),(draft,notes[1]),(notes[0],notes[1])]:values+=compare(left,right)
    return np.asarray(values,dtype=np.float64)

def before_solve(family,qid,split,mapping,generation):
    if family=='q35':
        if split=='fit':stages=json.loads((PREVIOUS/'reference'/family/(hashlib.sha256(qid.encode()).hexdigest()+'.json')).read_text())['stages']
        else:
            record=json.loads((ROOT/'experiments/b158_native_continuation_value/reference'/family/(hashlib.sha256(qid.encode()).hexdigest()+'.json')).read_text())
            stages={s['stage']:s for s in record['reference']['trace']}
        return [stages['ground']['answer'],stages['text']['answer']]
    notes=[]
    for root in ['visual','text']:
        old=json.loads(Path(mapping[split+'::'+family+'::'+root+'::'+qid]['prefix_record']).read_text())
        # Explicit curation, independent of final fusion output.
        parts=extract_sections(old['raw_prefix']);notes.append(parts['Evidence']+'\n'+parts['Answer'])
    return notes

def main():
    mapping=json.loads((SOURCE/'teacher/MAP.json').read_text());fullmap=json.loads((PREVIOUS/'teacher/MAP.json').read_text())
    calroot=ROOT/'experiments/b158_native_continuation_value';calmap=json.loads((calroot/'teacher/MAP.json').read_text())
    generation={split:{r['id']:r for r in read(SOURCE/'splits'/split/'generation.jsonl')} for split in ['fit','calibration']}
    early=json.loads((PREVIOUS/'VALUE_PROBE_COMPARISON.json').read_text())['models'];result={}
    atomic(HERE/'EXPERIMENT_SPEC.json',dict(hypothesis='After available branches finish, use cheap agreement/coverage features to decide whether final rewriting helps.',
        same_native_fit_question_pool=512,calibration_questions=128,extra_reader_or_teacher_generations=0,
        new_training_labels=False,online_neural_forwards=0,features='Question, draft, two prior evidence branches, token/number overlap and existing metadata; excludes final answer, grade and gold document ID.',
        objective='Same binary continuation-improves-any-metric target; FIT-only grouped CV; zero observed relative harm threshold on development cases not exited by the fixed early metadata gate.',
        fresh_confirmation_used=False,success_demonstrated=False))
    for family in ['q3','q35','gemma4_e4b']:
        xs=[];ys=[];groups=[];notes={}
        for path in sorted((PREVIOUS/'features/fit'/family).glob('*.json')):
            row=json.loads(path.read_text())
            if not row['eligible']:continue
            qid=row['question_id'];m=mapping['fit::'+family+'::'+row['prefix']+'::'+qid];old=json.loads(Path(m['prefix_record']).read_text())
            if qid not in notes:notes[qid]=before_solve(family,qid,'fit',mapping,generation)
            before=json.loads((SOURCE/'teacher/primary'/(m['primary']+'.json')).read_text())['judge']
            after=json.loads((PREVIOUS/'teacher/primary'/(fullmap[family+'::'+qid]+'.json')).read_text())['judge']
            xs.append(features(generation['fit'][qid]['question'],old['draft'],notes[qid],np.load(path.with_suffix('.npz'))['x'][-11:]))
            ys.append(int(any(int(after[k])>int(before[k]) for k in KEYS)));groups.append(row['source_group_id'])
        scale,model,trials,best=fit_probe(np.asarray(xs),np.asarray(ys),np.asarray(groups));dest=HERE/'heads'/family;dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'late.npz',mean=scale.mean_,scale=scale.scale_,coef=model.coef_[0],intercept=model.intercept_[0])
        atomic(dest/'TRAINING_RESULT.json',dict(fit_states=len(ys),feature_dimensions=len(xs[0]),selected=best,grouped_cv=trials,fit_only=True))
        rows=read(SOURCE/'data'/(family+'_calibration.jsonl'));full={qid:[int(json.loads((calroot/'teacher/primary'/(calmap[family+'::'+qid]+'.json')).read_text())['judge'][k]) for k in KEYS] for qid in generation['calibration']}
        early_exits=early[family]['zero_forward_metadata_control']['best']['accepted'];remaining=[r for r in rows if r['question_id'] not in early_exits]
        values={};thresholds={};notes={}
        for r in remaining:
            qid=r['question_id'];stem=hashlib.sha256(r['id'].encode()).hexdigest();p=PREVIOUS/'features/calibration'/family/(stem+'.json');meta=json.loads(p.read_text())
            if not meta['eligible']:continue
            if qid not in notes:notes[qid]=before_solve(family,qid,'calibration',mapping,generation)
            tick=time.perf_counter();x=features(r['question'],r['draft'],notes[qid],np.load(p.with_suffix('.npz'))['x'][-11:])
            values[r['id']]=dict(score=-float(model.predict_proba(scale.transform(x[None]))[0,1]),wall_seconds=time.perf_counter()-tick)
            atomic(HERE/'calibration'/family/(stem+'.json'),dict(id=r['id'],**values[r['id']],feature_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
        for root in sorted({r['prefix'] for r in remaining}):
            local=[r for r in remaining if r['prefix']==root and r['id'] in values]
            bad=[values[r['id']]['score'] for r in local if any(a<b for a,b in zip(r['primary_score'],full[r['question_id']]))]
            lower=max(bad,default=-float('inf'));safe=[values[r['id']]['score'] for r in local if values[r['id']]['score']>lower]
            thresholds[root]=(lower+min(safe))/2 if safe and np.isfinite(lower) else min(safe,default=1e30)
        accepted={};deltas=np.zeros(3,dtype=int);saved=0.
        for qid in generation['calibration']:
            eligible=[r for r in remaining if r['question_id']==qid and r['id'] in values and values[r['id']]['score']>=thresholds[r['prefix']]]
            if not eligible:continue
            chosen=max(eligible,key=lambda r:(values[r['id']]['score'],r['prefix']=='visual'));accepted[qid]=chosen['prefix']
            delta=np.asarray(chosen['primary_score'])-np.asarray(full[qid]);assert (delta>=0).all();deltas+=delta
            ref=json.loads((calroot/'reference'/family/(hashlib.sha256(qid.encode()).hexdigest()+'.json')).read_text())['reference']
            saved+=sum(s['generation_gpu_seconds'] for s in ref['trace'] if s['stage']=='solve')
        result[family]=dict(existing_early_exits=len(early_exits),additional_late_exits=len(accepted),accepted=accepted,
            quality_delta_counts=deltas.tolist(),late_solver_gpu_forecast=saved,thresholds=thresholds,
            cost_is_forecast_only=True,actual_interaction_with_early_exit_scheduling_not_measured=True)
        atomic(dest/'CALIBRATION.json',result[family]);print(json.dumps(dict(family=family,**{k:result[family][k] for k in ['additional_late_exits','late_solver_gpu_forecast']})),flush=True)
    atomic(HERE/'RESULTS.json',dict(models=result,success_demonstrated=False,fresh_confirmation_used=False))

if __name__=='__main__':main()
