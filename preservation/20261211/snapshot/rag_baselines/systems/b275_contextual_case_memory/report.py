"""Exact output-bank replay; never mistake it for measured conditional serving."""
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from systems.b275_contextual_case_memory.run import HERE
from systems.b156_native_source_clean_policy.native import read, atomic

def main():
    out={};selected={}
    def floor(v,j,r,idx):return bool((v[idx].sum(0)>=np.maximum(j[idx].sum(0),r[idx].sum(0))-.01*len(idx)).all() and v[idx].sum()>=max(j[idx].sum(),r[idx].sum()))
    for family in ['q3','q35']:
        labels={r['id']:r for r in read(HERE/'data'/(family+'.jsonl')) if r['split']=='calibration'};out[family]={}
        for mode in ['public','linear_probe','case_memory']:
            rows=[json.loads(p.read_text()) for p in sorted((HERE/'policy_scores'/family/mode).glob('*.json'))];assert len(rows)==128
            p=np.asarray([r['value_score'] for r in rows]);j=np.asarray([labels[r['id']]['grades']['joint'] for r in rows]);full=np.asarray([labels[r['id']]['grades']['full'] for r in rows]);cost=np.asarray([labels[r['id']]['original_solve_gpu_seconds'] for r in rows]);gate=np.asarray([r['gate_gpu_seconds'] for r in rows]);groups=[labels[r['id']]['source_group_id'] for r in rows];selection,check=next(iter(GroupKFold(2).split(np.arange(128),groups=groups)));unique=np.unique(p[selection]);grid=np.r_[-1e30,(unique[:-1]+unique[1:])/2,1e30];options=[]
            for tau in grid:
                use=p>tau;value=np.where(use[:,None],full,j)
                if floor(value,j,full,selection):options.append(dict(threshold=float(tau),score=int(value[selection].sum()),forecast_tail_saved=float((cost[selection]*(~use[selection])-gate[selection]).sum()),refine_cases=int(use[selection].sum())))
            choice=max(options,key=lambda c:(c['score'],c['forecast_tail_saved'],-c['refine_cases'])) if options else None;profile=None
            if choice:
                use=p>choice['threshold'];value=np.where(use[:,None],full,j);saved=float((cost[check]*(~use[check])-gate[check]).sum());repairs=((value[check]-j[check])>0).sum(0);quality=floor(value,j,full,check);nontrivial=0<int(use[check].sum())<len(check)
                profile=dict(check_cases=len(check),check_percent=(100*value[check].mean(0)).tolist(),joint_percent=(100*j[check].mean(0)).tolist(),full_percent=(100*full[check].mean(0)).tolist(),refine_cases=int(use[check].sum()),repairs_vs_joint=repairs.tolist(),harms_vs_joint=((value[check]-j[check])<0).sum(0).tolist(),avoided_full_harms=((value[check]-full[check])>0).sum(0).tolist(),quality_floor=quality,forecast_tail_gpu_saved=saved,nontrivial_routing=nontrivial,eligible_for_source_and_serving_check=bool(quality and saved>0 and nontrivial and repairs.sum()>0),not_actual_serving_cost=True)
                atomic(HERE/'frozen'/family/(mode+'.json'),dict(mode=mode,threshold=choice['threshold'],selection_ids=[rows[i]['id'] for i in selection],check_ids=[rows[i]['id'] for i in check],check_refine_ids=[rows[i]['id'] for i in check if use[i]],teacher_online=False))
            out[family][mode]=dict(selection_choice=choice,development_check=profile,mean_gate_gpu_seconds=float(gate.mean()))
        candidates=[m for m,v in out[family].items() if v['selection_choice']]
        if candidates:
            def rank(m):
                c=out[family][m]['selection_choice'];return(c['score'],c['forecast_tail_saved'],-c['refine_cases'],m=='public')
            mode=max(candidates,key=rank);selected[family]=dict(mode=mode,**out[family][mode]);frozen=json.loads((HERE/'frozen'/family/(mode+'.json')).read_text());frozen['mode_chosen_from_selection_half_only']=True;atomic(HERE/'frozen'/family/'selected.json',frozen)
        else:selected[family]=dict(mode=None,development_check=None)
    atomic(HERE/'POLICY_RESULTS.json',dict(families=out,selected=selected,common_method_eligible_for_next_check=all(v['development_check'] and v['development_check']['eligible_for_source_and_serving_check'] for v in selected.values()),quality_from_exact_original_answer_bank=True,reference_grader_unchanged=True,unseen_future_solver_answer_not_in_gate_inputs=True,all_costs_are_forecasts_until_matched_serving=True,reused_development_not_final_test=True,no_success_claim=True))

if __name__=='__main__':main()
