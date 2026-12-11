"""Identical frozen-readout and one-threshold recipe for both conditions."""
import hashlib,json
import numpy as np
import torch
from systems.b156_native_source_clean_policy.native import ROOT,read,atomic
from systems.b321_claim_supervision.data import HERE,condition_root
ARMS=['joint','text','refined','fusion']
def observations(condition,family):
    from systems.b304_bounded_portfolio.data import observations as old
    rows=old(family);root=condition_root(condition)
    for r in rows:
        p=root/'features'/family/(hashlib.sha256(r['id'].encode()).hexdigest()+'.json');m=json.loads(p.read_text());assert hashlib.sha256(p.with_suffix('.npz').read_bytes()).hexdigest()==m['feature_file_sha256'];z=np.load(p.with_suffix('.npz'));assert [m['unique_answers'][m['arm_indices'][a]] for a in ARMS]==r['answers'];r['source_features']={k:np.array([z[k][m['arm_indices'][a]] for a in ARMS]) for k in ['adapted','frozen']}
    return rows
def main():
    base=ROOT/'experiments/b297_expert_readout_repair';extra=ROOT/'experiments/b298_expanded_source_calibration';summary={}
    for condition in ['span','matched_control']:
        root=condition_root(condition);headroot=root/'readouts';headroot.mkdir(exist_ok=True)
        for f in ['q3','q35','gemma4_e4b']:
            assert (root/'training'/f/'TRAINING_COMPLETE.json').exists();assert len(list((root/'features'/f).glob('*.json')))==432
        for name,target in [('inputs',base/'inputs'),('features',root/'features')]:
            if not (headroot/name).exists():(headroot/name).symlink_to(target,target_is_directory=True)
        import systems.b297_expert_readout_repair.train as train
        train.HERE=headroot;train.CRITIC=root
        for f in ['q3','q35','gemma4_e4b']:
            train.main(f,source_labels=ROOT/'experiments/b300_extractable_source_labels/merged_source',export_dtype=torch.float64);old=torch.load(ROOT/'experiments/b302_consistent_source_repair/training'/f/'frozen_source_head.pt',weights_only=True);new=torch.load(headroot/'training'/f/'frozen_source_head.pt',weights_only=True);assert all(torch.equal(old[k],new[k]) for k in old),'Frozen-base absolute-readout control changed'
        dest=headroot/'calibration';dest.mkdir(exist_ok=True)
        for f in ['q3','q35','gemma4_e4b']:
            for r in read(extra/'inputs'/(f+'.jsonl')):
                stem=hashlib.sha256(r['id'].encode()).hexdigest();op=root/'features'/f/(stem+'.json');m=json.loads(op.read_text());assert m['input_sha256']==hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();answers={a:m['unique_answers'][m['arm_indices'][a]] for a in ARMS};assert all(answers[a]==v for a,v in r['answers'].items());p=dest/'records'/f/(stem+'.json');atomic(p,dict(m,complete=True,answers=answers,source_feature_compatibility_only=True))
                if not p.with_suffix('.npz').exists():p.with_suffix('.npz').symlink_to(op.with_suffix('.npz'))
        split=root/'CALIBRATION_SPLIT.json'
        if not split.exists():split.symlink_to(ROOT/'experiments/b292_trained_source_critic/CALIBRATION_SPLIT.json')
        frozen={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'training').glob('*/adapter/adapter_model.safetensors')};atomic(headroot/'ADDITIONAL_FROZEN_WEIGHTS.json',frozen)
        import systems.b298_expanded_source_calibration.calibrate as cal
        cal.CRITIC=root
        from systems.b302_consistent_source_repair.calibrate import run
        run(headroot)
        import systems.b305_within_question_ranker.run as rank
        rank.HERE=root/'rank';rank.DATA=headroot;rank.observations=lambda f,c=condition:observations(c,f);rank.main()
        for f in ['q3','q35','gemma4_e4b']:
            old=torch.load(ROOT/'experiments/b312_all_expert_difference_ranker/training'/f/'frozen_head.pt',weights_only=True);new=torch.load(root/'rank/training'/f/'frozen_head.pt',weights_only=True);assert all(torch.equal(old[k],new[k]) for k in old),'Frozen-base difference-ranker control changed'
        import systems.b307_observed_adequacy_exit.run as policy
        policy.HERE=root/'policy';policy.HEADS=root/'rank';policy.ABSOLUTE=headroot;policy.observations=lambda f,c=condition:observations(c,f);policy.main();summary[condition]=json.loads((root/'policy/RESULTS.json').read_text())
    atomic(HERE/'RESULTS.json',dict(conditions=summary,primary_condition='span',no_condition_selection_using_CHECK_or_B318=True,exact_same_readout_and_CAL_rule_as_B313=True,frozen_base_readout_controls_bit_exact=True,no_actual_new_serving_cost_claim=True))
    baseline=json.loads((ROOT/'experiments/b313_all_expert_adequacy_exit/RESULTS.json').read_text())['models'];comparisons={}
    for f,v in summary['span']['models'].items():
        b=baseline[f]['summary']['calibration'];s=v['summary'].get('calibration');control=summary['matched_control']['models'][f]['summary'].get('calibration')
        comparisons[f]=dict(baseline_counts=b['counts'],primary_counts=s['counts'] if s else None,matched_control_counts=control['counts'] if control else None,preserves_every_baseline_CAL_metric=bool(s and all(x>=y for x,y in zip(s['counts'],b['counts']))),strict_gain=bool(s and s['counts'][0]>b['counts'][0]),token_budget=bool(s and s['generated_tokens']<=s['reference_generated_tokens']))
    eligible=all(v['preserves_every_baseline_CAL_metric'] and v['token_budget'] for v in comparisons.values()) and any(v['strict_gain'] for v in comparisons.values())
    atomic(HERE/'PROMOTION_DECISION.json',dict(rule_sha256=hashlib.sha256((HERE/'PROMOTION_RULE.json').read_bytes()).hexdigest(),CAL_only=True,comparisons=comparisons,eligible_for_new_independent_confirmation=eligible,not_a_new_quality_or_serving_cost_claim=True))
    print(json.dumps({c:{f:dict(chosen=v['chosen'],summary=v['summary']) for f,v in x['models'].items()} for c,x in summary.items()}),flush=True)
if __name__=='__main__':main()
