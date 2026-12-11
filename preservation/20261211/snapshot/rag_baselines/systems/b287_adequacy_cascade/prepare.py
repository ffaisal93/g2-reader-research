"""Metadata-only TRAIN/validation split before new representative outcome labels."""
import hashlib,json,time
from systems.b156_native_source_clean_policy.native import ROOT,read,write,atomic
HERE=ROOT/'experiments/b287_adequacy_cascade'
SOURCE=ROOT/'experiments/b286_representative_training_actors'

def docs(r):return {r['source_group_id']}|{p['document_id'] for p in r['candidate_pages']}|{c['document_id'] for c in r['policy_chunks']}

def main():
    rows=read(SOURCE/'INPUTS.jsonl');native=[r for r in rows if r['curriculum']=='native_fit'];chart=[r for r in rows if r['curriculum']=='human_chart_train'];validation=[];targets=set()
    def digest(r):return hashlib.sha256(('adequacy287'+r['source_group_id']+r['id']).encode()).hexdigest()
    for s in ['prose','figure_or_table']:
        selected=[]
        for r in sorted((r for r in native if r['stratum']==s),key=digest):
            if r['source_group_id'] in targets:continue
            selected.append(r);targets.add(r['source_group_id'])
            if len(selected)==32:break
        assert len(selected)==32;validation.extend(selected)
    chart=sorted(chart,key=digest);validation.extend(chart[:64]);held=set().union(*(docs(r) for r in validation));fit=[r for r in rows if not docs(r)&held];assert not set().union(*(docs(r) for r in fit))&held
    ids={r['id'] for r in fit};valid_ids={r['id'] for r in validation};write(HERE/'SPLIT.jsonl',[dict(id=r['id'],source_group_id=r['source_group_id'],curriculum=r['curriculum'],split='fit' if r['id'] in ids else 'validation' if r['id'] in valid_ids else 'purged_source_overlap') for r in rows])
    atomic(HERE/'PROTOCOL.json',dict(split_before_new_representative_quality_readout=True,split_unix=time.time(),counts={k:sum(r['curriculum']==k for r in fit) for k in ['native_fit','human_chart_train']},validation_native=64,validation_chart=64,validation_native_one_question_per_target_paper=True,source_documents_disjoint_including_retrieved_distractors=True,fit_documents=sorted(set().union(*(docs(r) for r in fit))),validation_documents=sorted(held),no_failure_conditioning=True,no_eval_or_native_calibration_records=True,base_readers_unchanged=True,method='Input-only small adequacy prior may bypass text; otherwise generate T512, inspect its same-pass frozen state using a tiny ridge adequacy head, either return T or run unchanged J512. No online teacher or critique call.',training_target='Fully correct/factual/complete AND exact-excerpt source supported for the actual T actor, not a fabricated counterfactual.',hyperparameters=dict(input_prior_tree_depth=2,input_prior_min_leaf=20,ridge_alpha=1,hidden_blocks='Prompt, last, mean final-norm states, each TRAIN RMS scaled; standardized uncertainty/input structure features.'),calibration='Same finite5x6 prior/answer threshold grid for each reader, fitted only on the128 TRAIN-validation contexts. Minimize counterfactual collected GPU cost subject to no loss in strict/factual/complete versus both fixed J and T within each source domain. Compile static branches. Forecasts require actual serving and independent-source confirmation before any quality/cost claim.',pre_thresholds=[0,.25,.5,.75,1],answer_thresholds=[0,.25,.5,.75,1,'infinity'],failure_rule='If no nontrivial feasible policy forecasts lower cost, report failure; do not launch fresh confirmation or call static J an adaptive success.',selection_bias_caution='These are internal partitions of official TRAIN/FIT pools. Previously consumed native calibration remains development; only later unused-source confirmation is prospective.'))
    print(json.dumps(dict(train=len(fit),validation=len(validation),purged=len(rows)-len(fit)-len(validation))))

if __name__=='__main__':main()
