"""Metadata-only source-disjoint selection/check halves for the new critic."""
import hashlib,json,time
from collections import defaultdict
from systems.b292_trained_source_critic.data import HERE
from systems.b285_extraction_conditioned_router.run import source_groups
from systems.b156_native_source_clean_policy.native import read,atomic

def main():
    rows=[r for r in read(HERE/'data/q3.jsonl') if r['split']=='validation'];groups=defaultdict(list)
    for r,g in zip(rows,source_groups(rows)):groups[int(g)].append(r)
    groups=sorted(groups.values(),key=lambda rs:hashlib.sha256(('calibration292'+'|'.join(sorted(r['id'] for r in rs))).encode()).hexdigest());dp={(0,0,0):[]}
    for i,group in enumerate(groups):
        counts=(sum(r['curriculum']=='native_fit' and r['stratum']=='prose' for r in group),sum(r['curriculum']=='native_fit' and r['stratum']!='prose' for r in group),sum(r['curriculum']=='human_chart_train' for r in group))
        for old,path in list(dp.items()):
            new=tuple(x+y for x,y in zip(old,counts))
            if all(x<=cap for x,cap in zip(new,[16,16,32])):dp.setdefault(new,path+[i])
    assert (16,16,32) in dp;selection={r['id'] for i in dp[(16,16,32)] for r in groups[i]};check={r['id'] for r in rows}-selection
    def docs(items):return set().union(*({r['source_group_id']}|{p['document_id'] for p in r['candidate_pages']}|{c['document_id'] for c in r['policy_chunks']} for r in items))
    a=docs([r for r in rows if r['id'] in selection]);b=docs([r for r in rows if r['id'] in check]);assert not a&b and len(selection)==len(check)==64
    atomic(HERE/'CALIBRATION_SPLIT.json',dict(unix=time.time(),selection_ids=sorted(selection),check_ids=sorted(check),selection_source_documents=sorted(a),check_source_documents=sorted(b),source_disjoint_including_retrieved_distractors=True,selection_strata=[16,16,32],check_strata=[16,16,32],metadata_only=True,no_trained_critic_scores_used=True,prior_development_quality_of_underlying_pool_has_been_observed=True,not_a_new_prospective_test=True))
    atomic(HERE/'POLICY_PROTOCOL.json',dict(rule='Verify the observed J answer against retained original sources. If all three predicted qualities clear its threshold, return J; else optionally try independent T, verify T, and return it if adequate; otherwise use the unchanged full refinement.',thresholds=[0,.5,.75,.9,.95,1],try_text=[False,True],bounds='J threshold0 compiles to pure J. J threshold1 with no useful T compiles to ordinary full reference. T threshold0 after no J acceptance can compile to pure T. Impossible/unneeded verifier calls are removed.',same_selection_procedure_all_readers=True,selection='Choose on metadata-selected64 only: all three global metrics at least each fixed J/T/refinement control; among profiles forecast cheaper than full reference and not quality-dominated by cheaper J/T, maximize equal Avg3 then minimize forecast GPU cost. Static controls explicitly reported, not adaptive wins.',check='Freeze thresholds/program choice, then report the source-disjoint64-check half without refitting. Per-source-domain scores remain visible; no subgroup guarantee implied by global floors.',cost='Counterfactual stage sums only for screening. Parallel J and SEARCH; planning stages gated until decisions. Prefix snapshot and cached suffix costs included. Matched actual warm conditional execution and independent-source confirmation still required.',no_online_teacher=True,no_eval_records=True,no_oracle_in_online_features=True,late_refined_answer_scoring='Diagnostic only in the first primary policy; R is not an early input or a training actor.'))
    print('64selection/64check, disjoint complete evidence sources; no critic scores used')

if __name__=='__main__':main()
